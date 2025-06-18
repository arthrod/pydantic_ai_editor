import pytest
from pathlib import Path
from ..app import (
    create_initial_proposal,
    get_academic_feedback,
    get_sf_critique,
    revise_proposal,
    needs_rewrite,
    save_proposal
)


@pytest.mark.asyncio
async def test_create_initial_proposal():
    synopsis = "テストのあらすじです"
    result = await create_initial_proposal(synopsis)
    assert isinstance(result, str)
    assert len(result) > 0


@pytest.mark.asyncio
async def test_academic_feedback():
    proposal = "## プレミス\nテスト企画書"
    result = await get_academic_feedback(proposal)
    assert isinstance(result, str)
    assert len(result) > 0


@pytest.mark.asyncio
async def test_sf_critique():
    proposal = "## プレミス\nテスト企画書"
    result = await get_sf_critique(proposal)
    assert isinstance(result, str)
    assert len(result) > 0


@pytest.mark.asyncio
async def test_revise_proposal():
    proposal = "## プレミス\nテスト企画書"
    academic_feedback = "学者の意見"
    sf_critique = "SFファンの批評"
    result = await revise_proposal(proposal, academic_feedback, sf_critique)
    assert isinstance(result, str)
    assert len(result) > 0


@pytest.mark.asyncio
async def test_needs_rewrite():
    proposal = "## プレミス\nテスト企画書"
    result = await needs_rewrite(proposal)
    assert isinstance(result, bool)


def test_save_proposal():
    test_content = "テスト企画書"
    test_filename = "test.txt"
    test_version = 0
    
    save_proposal(test_content, test_filename, test_version)
    
    output_path = Path(f"data/{test_filename}.{test_version}")
    assert output_path.exists()
    assert output_path.read_text(encoding="utf-8") == test_content
    
    # Clean up
    output_path.unlink()
