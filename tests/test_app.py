import pytest
from app import SynopsisState, refine_synopsis


@pytest.mark.asyncio
async def test_graph_runs():
    state = SynopsisState("hello")
    result = await refine_synopsis(state)
    assert result == "hello [academic improved] [editorial improved] [author improved]"
    assert state.turn == 3


@pytest.mark.asyncio
async def test_graph_with_empty_input():
    state = SynopsisState("")
    result = await refine_synopsis(state)
    assert result == " [academic improved] [editorial improved] [author improved]"
    assert state.turn == 3


@pytest.mark.asyncio
async def test_graph_with_special_characters():
    state = SynopsisState("!@#$%^&*()")
    result = await refine_synopsis(state)
    assert result == "!@#$%^&*() [academic improved] [editorial improved] [author improved]"
    assert state.turn == 3
