import asyncio
import pytest
from adaptive_apple.reuse import RequestScope


def test_independent_dependencies():
    async def run():
        a, b = RequestScope(), RequestScope()
        calls = []

        async def double(values):
            calls.append(values)
            return 2 * values["x"]

        def invoke(scope, rev="one"):
            return scope.pure("features", rev, ["x"], double)
        a.bind("x", 5)
        b.bind("x", 2)
        assert await asyncio.gather(invoke(a), invoke(a), invoke(b)) == [10, 10, 4]
        a.bind("y", 7)
        assert await invoke(a) == 10 and len(calls) == 2
        a.bind("x", 8)
        assert await invoke(a) == 16 and len(calls) == 3
        assert await invoke(a, "two") == 16 and len(calls) == 4
        a.clear()
        with pytest.raises(KeyError):
            await invoke(a)
    asyncio.run(run())
