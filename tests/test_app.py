import pytest
from pathlib import Path
from ..app import ProposalWorkflow, FileManager, PromptLoader


@pytest.fixture
def workflow():
    """テスト用のワークフローを作成"""
    return ProposalWorkflow("gpt-4o-mini", "gpt-4o-mini", False)

@pytest.fixture
def creative_workflow():
    """テスト用のクリエイティブワークフローを作成"""
    return ProposalWorkflow("gpt-4o-mini", "gpt-4o-mini", True)


@pytest.fixture
def file_manager():
    """テスト用のファイルマネージャーを作成"""
    return FileManager()


@pytest.fixture
def prompt_loader():
    """テスト用のプロンプトローダーを作成"""
    return PromptLoader()


@pytest.mark.asyncio
async def test_analyze_core_elements(workflow):
    synopsis = "テストのあらすじです"
    result = await workflow.analyze_core_elements(synopsis)
    assert isinstance(result, str)
    assert len(result) > 0
    assert "核となる要素" in result


@pytest.mark.asyncio
async def test_create_initial_proposal(workflow):
    synopsis = "テストのあらすじです"
    core_elements = "【核となる要素】\n- 中心テーマ: テスト"
    result = await workflow.create_initial_proposal(synopsis, core_elements)
    assert isinstance(result, str)
    assert len(result) > 0


@pytest.mark.asyncio
async def test_academic_feedback(workflow):
    proposal = "## プレミス\nテスト企画書"
    result = await workflow.get_feedback(proposal)
    academic_feedback, sf_critique, innovation_feedback = result
    assert isinstance(academic_feedback, str)
    assert isinstance(sf_critique, str)
    assert len(academic_feedback) > 0
    assert len(sf_critique) > 0
    # 通常モードでは革新フィードバックは空
    assert innovation_feedback == ""

@pytest.mark.asyncio
async def test_creative_feedback(creative_workflow):
    proposal = "## プレミス\nテスト企画書"
    result = await creative_workflow.get_feedback(proposal)
    academic_feedback, sf_critique, innovation_feedback = result
    assert isinstance(academic_feedback, str)
    assert isinstance(sf_critique, str)
    assert isinstance(innovation_feedback, str)
    assert len(academic_feedback) > 0
    assert len(sf_critique) > 0
    assert len(innovation_feedback) > 0


@pytest.mark.asyncio
async def test_revise_proposal(workflow):
    proposal = "## プレミス\nテスト企画書"
    academic_feedback = "学者の意見"
    sf_critique = "SFファンの批評"
    innovation_feedback = ""
    core_elements = "【核となる要素】\n- 中心テーマ: テスト"
    result = await workflow.revise_proposal(proposal, academic_feedback, sf_critique, innovation_feedback, core_elements)
    assert isinstance(result, str)
    assert len(result) > 0


@pytest.mark.asyncio
async def test_evaluate_proposal(workflow):
    proposal = "## プレミス\nテスト企画書"
    result = await workflow.evaluate_proposal(proposal)
    assert isinstance(result, bool)


def test_prompt_loader(prompt_loader):
    """プロンプトローダーのテスト"""
    # 既存のプロンプトファイルを読み込めることを確認
    core_prompt = prompt_loader.load_prompt("core_preserving_agent")
    assert isinstance(core_prompt, str)
    assert len(core_prompt) > 0
    assert "核となる要素" in core_prompt

    # 存在しないファイルではエラーが発生することを確認
    with pytest.raises(FileNotFoundError):
        prompt_loader.load_prompt("nonexistent_agent")


def test_save_proposal(file_manager):
    test_content = "テスト企画書"
    test_filename = "test.txt"
    test_version = 0

    file_manager.save_proposal(test_content, test_filename, test_version)

    output_path = Path(f"{test_filename}.{test_version}")
    assert output_path.exists()
    assert output_path.read_text(encoding="utf-8") == test_content

    # Clean up
    output_path.unlink()
