"""Allowed batch sizes for synthetic 14A graphs only."""
SIZES = (16, 64, 128, 256, 512)


def check_size(batch_size):
    if type(batch_size) is not int or batch_size not in SIZES:
        raise ValueError(f'Expected a synthetic batch size in {SIZES}')
