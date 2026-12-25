import pytest
from adaptive_apple.attention import AttentionPlan


@pytest.mark.parametrize("size", [128, 256, 512])
def test_query_partition(size):
    assert AttentionPlan(2, 3, 32, 513, 255, size).chunks() == (size,)*(512//size)+(1,)
    assert AttentionPlan(1, 1, 16, 7, 45, size).chunks() == (7,)
    assert AttentionPlan(1, 1, 16, size, 45, size).chunks() == (size,)


def test_budget():
    with pytest.raises(ValueError, match="budget"):
        AttentionPlan(1, 12, 64, 4096, 4096, 128).chunks()
    assert len(AttentionPlan(1, 12, 64, 4096, 4096, 128, False).chunks()) == 32
    with pytest.raises(ValueError):
        AttentionPlan(1, 1, 16, -1, 45, 256).chunks()
