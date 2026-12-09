"""``gather_cat_to_rank`` on a real gloo group: the two-rank pair path broadcasts instead of reducing, and the windowed
path skips the destination's own window."""

import datetime
import json

import pytest
import torch
from torch.distributed import distributed_c10d as c10d

from halo.runtime import collectives
from halo.runtime.collectives import gather_cat_to_rank
from tests.common.collective_recorder import rebind_everywhere
from tests.common.gloo import run_gloo_ranks

PG_TIMEOUT = datetime.timedelta(seconds=90)
# One rank's span in bytes: 12 float32 values.
_SPAN_BYTES = 12 * 4


def _payload(rank: int) -> torch.Tensor:
    """Distinct per rank, so the concatenation order shows in the result."""
    return torch.arange(rank * 12, rank * 12 + 12, dtype=torch.float32).reshape(3, 4)


def _noncontiguous_payload(rank: int) -> torch.Tensor:
    """A strided view holding the same values as :func:`_payload`."""
    wide = torch.zeros(3, 8)
    wide[:, ::2] = _payload(rank)
    return wide[:, ::2]


def _pair_worker(rank: int, dst: int, receive: bool, noncontiguous: bool, dtype: torch.dtype) -> None:
    reduce = c10d.reduce

    def refuse(*args, **kwargs):
        raise AssertionError("dist.reduce reached; the pair path issues only broadcasts")

    tensor = _noncontiguous_payload(rank) if noncontiguous else _payload(rank)
    tensor = tensor.to(dtype)
    expected = torch.cat([_payload(peer).to(dtype) for peer in range(2)])
    with rebind_everywhere({reduce: refuse}):
        result = gather_cat_to_rank(tensor, None, 2, dst=dst, receive=receive)
    if rank != dst or not receive:
        assert result is None, f"rank {rank}: {result}"
    else:
        assert torch.equal(result, expected), f"rank {rank}: {result}"


def _windowed_worker(rank: int, window: int, dst: int, tmp_dir: str) -> None:
    rounds: list[int] = []
    reduce = c10d.reduce

    def recording_reduce(tensor, *args, **kwargs):
        rounds.append(tensor.numel())
        return reduce(tensor, *args, **kwargs)

    collectives._GATHER_WINDOW_BYTES = window
    with rebind_everywhere({reduce: recording_reduce}):
        result = gather_cat_to_rank(_payload(rank), None, 4, dst=dst)
    expected = torch.cat([_payload(peer) for peer in range(4)]) if rank == dst else None
    record = {
        "rounds": rounds,
        "exact": None if expected is None else bool(torch.equal(result, expected)),
        "none_elsewhere": result is None if expected is None else True,
    }
    with open(f"{tmp_dir}/rank{rank}.json", "w") as handle:
        json.dump(record, handle)


@pytest.mark.cpu
@pytest.mark.parametrize("dst", [0, 1])
def test_pair_path_gathers_in_rank_order(dst):
    run_gloo_ranks(_pair_worker, 2, dst, True, False, torch.float32, pg_timeout=PG_TIMEOUT)


@pytest.mark.cpu
def test_pair_path_without_receive_returns_none_on_dst():
    run_gloo_ranks(_pair_worker, 2, 0, False, False, torch.float32, pg_timeout=PG_TIMEOUT)


@pytest.mark.cpu
def test_pair_path_accepts_a_noncontiguous_tensor():
    run_gloo_ranks(_pair_worker, 2, 1, True, True, torch.float32, pg_timeout=PG_TIMEOUT)


@pytest.mark.cpu
def test_pair_path_rides_the_uint8_view_for_int16():
    run_gloo_ranks(_pair_worker, 2, 0, True, False, torch.int16, pg_timeout=PG_TIMEOUT)


@pytest.mark.cpu
@pytest.mark.parametrize("dst", [0, 3])
def test_windowed_path_is_exact_and_skips_the_dst_window(dst, tmp_path):
    world = 4
    run_gloo_ranks(_windowed_worker, world, _SPAN_BYTES, dst, str(tmp_path), pg_timeout=PG_TIMEOUT)
    # Four one-span windows, of which the dst's own needs no reduce on any rank.
    total_windows = world
    for rank in range(world):
        record = json.loads((tmp_path / f"rank{rank}.json").read_text())
        assert record["rounds"] == [_SPAN_BYTES] * (total_windows - 1), f"rank {rank}: {record['rounds']}"
        assert record["none_elsewhere"], f"rank {rank}"
        if rank == dst:
            assert record["exact"], f"rank {rank}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
