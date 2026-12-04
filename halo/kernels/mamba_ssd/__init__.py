"""mamba-ssm 2.3.2.post1's Triton SSD kernels (Apache-2.0, see LICENSE), cut to what Nemotron-H's training mixer
runs: ``ssd_combined.conv_scan_gated_norm`` (causal conv, chunk scan, gated RMSNorm) and the kernels it reaches. The
kernels are upstream's but for imports; the autograd function is upstream's reduced to that one configuration. The
rerun installs nothing, and the package's own __init__ imports a CUDA extension the images do not build."""
