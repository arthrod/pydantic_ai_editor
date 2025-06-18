import pytest
from ..app import needs_rewrite


@pytest.mark.asyncio
async def test_needs_rewrite_returns_bool():
    result = await needs_rewrite("hello")
    assert isinstance(result, bool)


@pytest.mark.asyncio
async def test_needs_rewrite_with_empty_input():
    result = await needs_rewrite("")
    assert isinstance(result, bool)


@pytest.mark.asyncio
async def test_needs_rewrite_with_japanese_text():
    result = await needs_rewrite("これはテストです")
    assert isinstance(result, bool)
