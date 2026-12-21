"""Boundaries in peer-local token coordinates. Last boundary excludes TP padding."""


def peer_edges(length, split):
    if length < 512:
        return (0, length)
    if split == "half":
        return (0, length // 2, length)
    if split == "front60":
        return (0, round(3 * length / (5 * 128)) * 128, length)
    if split == "thirds":
        return (0, round(length / 384) * 128, round(2 * length / 384) * 128, length)
    raise ValueError(f"unknown peer split {split}")
