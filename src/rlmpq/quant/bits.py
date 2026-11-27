"""Torch-free constants shared by the quantizer and the scripts (importable in CI without torch)."""

FULL_PRECISION_BITS = 16  # w_bits / a_bits of 16 leaves that side unquantized (W4A16 / W16A4 diagnostics)
