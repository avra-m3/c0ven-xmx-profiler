"""Logical matrix work and tensor traffic estimates, excluding auxiliary scalar operations."""

from profiler.adapter import Work


def dense(shape: dict, precision: str) -> Work:
    """Count one M by K times K by N product; half-width inputs and float or half output."""
    m, n, k = shape["tokens"], shape["rows"], shape["k"]
    return Work(precision, 2 * m * n * k, 2 * (m + n) * k + (2 if shape.get("half") else 4) * m * n)


def expert(shape: dict, gate: bool, block_cost: int = 144) -> Work:
    """Count down or fused gate/up products, block_cost bytes per 256 weights per expert and half activations."""
    m, n, k = shape["assignments"], shape["rows"], shape["k"]
    matrices = 2 if gate else 1
    return Work(
        "f16",
        2 * matrices * m * n * k,
        matrices * n * (k // 256) * block_cost * shape.get("experts", 1) + 2 * m * (k + n),
    )


def attention(shape: dict, flash: bool) -> Work:
    """Estimate useful score/value work, unique KV, indices, scaled queries, gates and output."""
    rows, pos, cards = shape["rows"], shape["position"], shape["cards"]
    h = (24 if flash else 16) // cards
    pairs = sum(n if n <= 2051 else 2051 if flash else 2048 + n % 4 for n in range(pos + 1, pos + rows + 1))
    traffic = rows * h * 256 * 8 + min(pos + rows, pairs) * (2 // cards) * 256 * 4 + 4 * pairs
    return Work("f16", 4 * pairs * h * 256, traffic)


def index(shape: dict) -> Work:
    """Count three split dot products for each head and active block on partition zero."""
    m, pos, c = shape["rows"], shape["position"], shape["cards"]
    counts = [(n // 4 + c - 1) // c if n > 2051 else 0 for n in range(pos + 1, pos + m + 1)]
    return Work("f16", 6 * sum(counts) * 4 * 128, 4 * ((m * 4 + max(counts)) * 128 + sum(counts)))


def vision(shape: dict) -> Work:
    """Count useful unpadded QK and PV work; use the padded query and KV strides."""
    m, n = shape["queries"], shape["positions"]
    return Work("f16", 4 * m * n * 1152, 2 * ((m + 2 * n) * 1280 + m * 1152))


def gdn(shape: dict) -> Work:
    """Count triangular KK and two WY products per chunk. Exclude the triangular inverse."""
    m, h, k = shape["rows"], shape["heads"], shape["keys"]
    chunks = [min(64, m - i) for i in range(0, m, 64)]
    pairs = sum(n * (n - 1) // 2 + n * (n + 1) for n in chunks)
    traffic = 4 * (m * ((k + 3 * h) * 128 + 2 * h) + len(chunks) * (k * 128 * 64 + h * 128))
    return Work("tf32", 2 * 128 * h * pairs, traffic)
