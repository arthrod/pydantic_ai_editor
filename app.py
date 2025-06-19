from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
from typing import Tuple

import coloredlogs
from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIModel

load_dotenv()


# ログ設定
def setup_logger():
    """ログ設定を初期化"""
    logger = logging.getLogger("proposal_generator")
    logger.setLevel(logging.INFO)

    # logsディレクトリが存在しない場合は作成
    Path("logs").mkdir(exist_ok=True)

    # ファイルハンドラー
    file_handler = logging.FileHandler("logs/app.log", encoding="utf-8")
    file_handler.setLevel(logging.INFO)

    # ファイル用フォーマッター（色なし）
    file_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(file_formatter)

    # コンソール用カラーログ設定
    coloredlogs.install(
        level="INFO",
        logger=logger,
        fmt="%(asctime)s %(name)s[%(process)d] %(levelname)s %(message)s",
        field_styles={
            "asctime": {"color": "green"},
            "name": {"color": "blue"},
            "levelname": {"color": "magenta", "bold": True},
            "process": {"color": "cyan"},
        },
        level_styles={
            "debug": {"color": "cyan"},
            "info": {"color": "white"},
            "warning": {"color": "yellow"},
            "error": {"color": "red"},
            "critical": {"color": "red", "bold": True},
        },
    )

    logger.addHandler(file_handler)
    return logger


def log_agent_output(agent_name: str, input_text: str, output_text: str, logger: logging.Logger):
    """エージェントの入出力をログに記録"""
    # エージェント別の色設定
    agent_colors = {
        "核保存エージェント": "🔒",
        "作家エージェント": "✍️",
        "学術補強エージェント": "📚",
        "学術革新エージェント": "🧬",
        "SF補強エージェント": "🚀",
        "SF革命エージェント": "💥",
        "破壊的革新エージェント": "⚡",
        "編集者エージェント": "✂️",
    }

    icon = agent_colors.get(agent_name, "🤖")

    logger.info(f"{icon} === {agent_name} 実行開始 ===")
    logger.info(f"{icon} 入力: {input_text[:100]}{'...' if len(input_text) > 100 else ''}")
    logger.info(f"{icon} 出力: {output_text[:200]}{'...' if len(output_text) > 200 else ''}")
    logger.info(f"{icon} === {agent_name} 実行完了 ===")


def log_llm_response(agent_name: str, full_response: str, logger: logging.Logger):
    """LLMの完全なレスポンスをログに記録"""
    agent_colors = {
        "核保存エージェント": "🔒",
        "作家エージェント": "✍️",
        "学術補強エージェント": "📚",
        "学術革新エージェント": "🧬",
        "SF補強エージェント": "🚀",
        "SF革命エージェント": "💥",
        "破壊的革新エージェント": "⚡",
        "編集者エージェント": "✂️",
    }

    icon = agent_colors.get(agent_name, "🤖")

    logger.info(f"{icon} === {agent_name} 完全出力 ===")
    for i, line in enumerate(full_response.split("\n"), 1):
        if line.strip():
            logger.info(f"{icon} {i:03d}: {line}")
    logger.info(f"{icon} === 出力終了 ===\n")


logger = setup_logger()


class PromptLoader:
    """プロンプトファイルを読み込むクラス"""

    def __init__(self, prompts_dir: str = "data/prompts"):
        self.prompts_dir = Path(prompts_dir)

    def load_prompt(self, agent_name: str) -> str:
        """指定されたエージェントのプロンプトを読み込み"""
        prompt_file = self.prompts_dir / f"{agent_name}.txt"
        if not prompt_file.exists():
            error_msg = f"プロンプトファイル '{prompt_file}' が見つかりません"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)

        prompt = prompt_file.read_text(encoding="utf-8").strip()
        logger.info(f"プロンプト読み込み完了: {prompt_file}")
        return prompt


class ProposalWorkflow:
    """SF小説企画書生成ワークフロー"""

    def __init__(self, model_name: str, writer_model_name: str, creative_mode: bool = False):
        self.model_name = model_name  # 補強・評価エージェント用
        self.writer_model_name = writer_model_name  # 作家エージェント用
        self.creative_mode = creative_mode  # クリエイティブモード
        self.prompt_loader = PromptLoader()
        self.core_preserving_agent = self._create_core_preserving_agent()
        self.writer_agent = self._create_writer_agent()
        self.academic_agent = self._create_academic_agent()
        self.sf_fan_agent = self._create_sf_fan_agent()
        self.innovation_agent = self._create_innovation_agent() if creative_mode else None
        self.editorial_agent = self._create_editorial_agent()

    def _create_core_preserving_agent(self) -> Agent:
        """核保存エージェントを作成"""
        prompt = self.prompt_loader.load_prompt("core_preserving_agent")
        return Agent(
            OpenAIModel(self.model_name),
            output_type=str,
            system_prompt=prompt,
        )

    def _create_writer_agent(self) -> Agent:
        """作家エージェントを作成"""
        prompt_file = "creative_writer_agent" if self.creative_mode else "writer_agent"
        prompt = self.prompt_loader.load_prompt(prompt_file)
        return Agent(
            OpenAIModel(self.writer_model_name),
            output_type=str,
            system_prompt=prompt,
        )

    def _create_academic_agent(self) -> Agent:
        """学術補強エージェントを作成"""
        prompt_file = "creative_academic_agent" if self.creative_mode else "academic_agent"
        prompt = self.prompt_loader.load_prompt(prompt_file)
        return Agent(
            OpenAIModel(self.model_name),
            output_type=str,
            system_prompt=prompt,
        )

    def _create_sf_fan_agent(self) -> Agent:
        """SF補強エージェントを作成"""
        prompt_file = "creative_sf_fan_agent" if self.creative_mode else "sf_fan_agent"
        prompt = self.prompt_loader.load_prompt(prompt_file)
        return Agent(
            OpenAIModel(self.model_name),
            output_type=str,
            system_prompt=prompt,
        )

    def _create_innovation_agent(self) -> Agent:
        """革新エージェントを作成（クリエイティブモード専用）"""
        prompt = self.prompt_loader.load_prompt("creative_innovation_agent")
        return Agent(
            OpenAIModel(self.model_name),
            output_type=str,
            system_prompt=prompt,
        )

    def _create_editorial_agent(self) -> Agent:
        """編集者エージェントを作成"""
        prompt = self.prompt_loader.load_prompt("editorial_agent")
        return Agent(
            OpenAIModel(self.model_name),
            output_type=bool,
            system_prompt=prompt,
        )

    async def analyze_core_elements(self, synopsis: str) -> str:
        """あらすじから核となる要素を分析"""
        agent_name = "核保存エージェント"

        result = await self.core_preserving_agent.run(synopsis)
        core_elements = result.output

        log_agent_output(agent_name, synopsis, core_elements, logger)
        log_llm_response(agent_name, core_elements, logger)

        return core_elements

    async def create_initial_proposal(self, synopsis: str, core_elements: str = None) -> str:
        """あらすじから初期企画書を作成"""
        agent_name = "作家エージェント"

        if self.creative_mode:
            # クリエイティブモード: 原作を踏み台として自由に創作
            prompt = f"""以下のあらすじを踏み台として、全く新しい革命的な企画書を作成してください。

【参考あらすじ（自由に変更可能）】
{synopsis}

原作の制約は一切ありません。想像力を最大限に解放し、爆発的で革新的なアイデアで企画書を作成してください。"""
        else:
            # 通常モード: 核要素を保持
            prompt = f"""以下のあらすじを企画書に変換してください。核となる要素は絶対に変更しないでください。

【あらすじ】
{synopsis}

【核となる要素（変更禁止）】
{core_elements}

上記の核となる要素を保持しながら企画書を作成してください。"""

        result = await self.writer_agent.run(prompt)
        output = result.output

        log_agent_output(agent_name, prompt, output, logger)
        log_llm_response(agent_name, output, logger)

        return output

    async def get_feedback(self, proposal: str) -> Tuple[str, str, str]:
        """学者とSFファンからフィードバックを取得"""
        print("学者の意見を取得中...")
        academic_agent_name = "学術補強エージェント" if not self.creative_mode else "学術革新エージェント"

        academic_result = await self.academic_agent.run(proposal)
        academic_feedback = academic_result.output

        log_agent_output(academic_agent_name, proposal, academic_feedback, logger)
        log_llm_response(academic_agent_name, academic_feedback, logger)

        print("SFファンの批評を取得中...")
        sf_agent_name = "SF補強エージェント" if not self.creative_mode else "SF革命エージェント"

        sf_result = await self.sf_fan_agent.run(proposal)
        sf_critique = sf_result.output

        log_agent_output(sf_agent_name, proposal, sf_critique, logger)
        log_llm_response(sf_agent_name, sf_critique, logger)

        # クリエイティブモードでは革新エージェントからの爆発的アイデアも取得
        innovation_feedback = ""
        if self.creative_mode:
            print("破壊的イノベーターの提案を取得中...")
            innovation_agent_name = "破壊的革新エージェント"
            
            innovation_result = await self.innovation_agent.run(proposal)
            innovation_feedback = innovation_result.output
            
            log_agent_output(innovation_agent_name, proposal, innovation_feedback, logger)
            log_llm_response(innovation_agent_name, innovation_feedback, logger)

        return academic_feedback, sf_critique, innovation_feedback

    async def revise_proposal(self, proposal: str, academic_feedback: str, sf_critique: str, innovation_feedback: str = "", core_elements: str = None) -> str:
        """フィードバックを反映して企画書を改訂"""
        agent_name = "作家エージェント"

        if self.creative_mode:
            # クリエイティブモード: 爆発的アイデアで大胆に改訂
            prompt = f"""以下の企画書を、革新的な意見を参考に爆発的に改訂してください。制約は一切ありません。

【現在の企画書】
{proposal}

【学術革新の意見】
{academic_feedback}

【SF革命の意見】
{sf_critique}

【破壊的革新の提案】
{innovation_feedback}

## 改訂の方針
- 既存の概念を根底から覆してください
- 爆発的で革命的なアイデアを積極的に採用してください
- 読者の常識を完全に破壊する作品を目指してください
- 制約、論理、常識を全て無視してください

改訂版の企画書を同じフォーマットで出力してください。"""
        else:
            # 通常モード: 核要素を保持して改訂
            prompt = f"""以下の企画書を、補強エージェントの意見を参考に改訂してください。核となる要素は絶対に変更しないでください。

【現在の企画書】
{proposal}

【核となる要素（変更禁止）】
{core_elements}

【学術補強の意見】
{academic_feedback}

【SF補強の意見】
{sf_critique}

## 改訂の方針
- 核となる要素は絶対に変更しません
- 補強意見は既存要素の深化にのみ活用します
- 新しい要素を追加する場合は、既存要素と完全に整合性を保ちます
- 感情の導線に特に注意してください

改訂版の企画書を同じフォーマットで出力してください。"""

        result = await self.writer_agent.run(prompt)
        output = result.output

        log_agent_output(f"{agent_name}（改訂）", prompt, output, logger)
        log_llm_response(f"{agent_name}（改訂）", output, logger)

        return output

    async def evaluate_proposal(self, proposal: str) -> bool:
        """編集者による企画書評価"""
        agent_name = "編集者エージェント"

        result = await self.editorial_agent.run(proposal)
        output = result.output

        log_agent_output(agent_name, proposal, str(output), logger)
        log_llm_response(agent_name, str(output), logger)

        return output


class FileManager:
    """ファイル操作を管理するクラス"""

    @staticmethod
    def load_synopsis(filename: str) -> str:
        """あらすじファイルを読み込み"""
        synopsis_path = Path(filename)
        if not synopsis_path.exists():
            error_msg = f"ファイル '{synopsis_path}' が見つかりません"
            logger.error(f"❌ {error_msg}")
            raise FileNotFoundError(error_msg)

        synopsis = synopsis_path.read_text(encoding="utf-8").strip()
        print(f"あらすじを読み込みました: {synopsis_path}")
        logger.info(f"📖 あらすじファイル読み込み完了: {synopsis_path}")
        logger.info(f"📖 読み込んだあらすじ: {synopsis[:100]}{'...' if len(synopsis) > 100 else ''}")
        return synopsis

    @staticmethod
    def save_proposal(content: str, filename: str, version: int) -> None:
        """企画書をファイルに保存"""
        output_path = Path(f"{filename}.{version}")
        output_path.write_text(content, encoding="utf-8")
        print(f"企画書を保存しました: {output_path}")
        logger.info(f"💾 企画書ファイル保存完了: {output_path}")
        logger.info(f"💾 保存した企画書内容: {content[:100]}{'...' if len(content) > 100 else ''}")


class ProposalGenerator:
    """企画書生成の全体プロセスを管理"""

    def __init__(self, model_name: str, writer_model_name: str, creative_mode: bool = False, early_evaluation: bool = False):
        self.workflow = ProposalWorkflow(model_name, writer_model_name, creative_mode)
        self.file_manager = FileManager()
        self.creative_mode = creative_mode
        self.early_evaluation = early_evaluation
        
        mode_text = "🎨 クリエイティブモード" if creative_mode else "🔒 原作尊重モード"
        print(f"使用モデル: {model_name} (作家: {writer_model_name}) - {mode_text}")
        logger.info(f"🚀 ProposalGenerator初期化完了 - 共通モデル: {model_name}, 作家モデル: {writer_model_name}, {mode_text}, 早期評価: {early_evaluation}")

    async def process(self, filename: str) -> None:
        """あらすじファイルを処理して企画書を生成"""
        logger.info(f"🎬 企画書生成プロセス開始 - ファイル: {filename}")
        try:
            # あらすじを読み込み
            synopsis = self.file_manager.load_synopsis(filename)

            # 核となる要素を分析（クリエイティブモードでは分析のみ、保護はしない）
            core_elements = None
            if not self.creative_mode:
                core_elements = await self._analyze_core_elements(synopsis, filename)

            # 初期企画書作成
            proposal = await self._create_initial_proposal(synopsis, core_elements, filename)

            # 最大3ターンの改善ループ
            await self._improvement_loop(proposal, core_elements, filename)

            logger.info("✅ 企画書生成プロセス正常終了")

        except FileNotFoundError as e:
            error_msg = f"❌ エラー: {e}"
            print(error_msg)
            logger.error(error_msg)
        except Exception as e:
            error_msg = f"💥 予期しないエラーが発生しました: {e}"
            print(error_msg)
            logger.error(error_msg, exc_info=True)

    async def _analyze_core_elements(self, synopsis: str, filename: str) -> str:
        """核となる要素を分析"""
        print("\n=== 核となる要素を分析中 ===")
        core_elements = await self.workflow.analyze_core_elements(synopsis)
        # 核要素を保存
        core_filename = f"{filename}_core"
        self.file_manager.save_proposal(core_elements, core_filename, 0)
        return core_elements

    async def _create_initial_proposal(self, synopsis: str, core_elements: str, filename: str) -> str:
        """初期企画書を作成"""
        mode_text = "🎨 革新的企画書作成中" if self.creative_mode else "🔒 初期企画書作成中"
        print(f"\n=== {mode_text} ===")
        proposal = await self.workflow.create_initial_proposal(synopsis, core_elements)
        self.file_manager.save_proposal(proposal, filename, 0)
        return proposal

    async def _improvement_loop(self, proposal: str, core_elements: str, filename: str) -> None:
        """改善ループを実行"""
        logger.info("🔄 改善ループ開始")
        for turn in range(1, 4):
            print(f"\n=== ターン {turn} 開始 ===")
            logger.info(f"🔄 === ターン {turn} 開始 ===")

            # フィードバック取得
            academic_feedback, sf_critique, innovation_feedback = await self.workflow.get_feedback(proposal)

            # 企画書改訂
            revision_text = "🎨 爆発的改訂中..." if self.creative_mode else "🔒 企画書を改訂中..."
            print(revision_text)
            proposal = await self.workflow.revise_proposal(proposal, academic_feedback, sf_critique, innovation_feedback, core_elements)
            self.file_manager.save_proposal(proposal, filename, turn)

            # 編集者による評価
            evaluation_turn = 1 if self.early_evaluation else 2
            if turn >= evaluation_turn:
                needs_revision = await self._evaluate_proposal(proposal)
                if not needs_revision:
                    print(f"✅ 編集者承認！ターン {turn} で完了しました。")
                    logger.info(f"🎉 編集者承認によりターン {turn} で完了")
                    break
                else:
                    if turn == 3:
                        print("⚠️ 3ターン達成。これ以上のリライトはありません。")
                        logger.info("⏹️ 3ターン達成により終了")
                    else:
                        print(f"📝 リライトが必要です。ターン {turn + 1} に進みます...")
                        logger.info(f"🔄 リライト必要によりターン {turn + 1} に進行")
            else:
                print(f"✅ ターン {turn} 完了。次のターンに進みます。")
                logger.info(f"✅ ターン {turn} 完了")

    async def _evaluate_proposal(self, proposal: str) -> bool:
        """企画書を評価"""
        print("編集者による判定中...")
        return await self.workflow.evaluate_proposal(proposal)


def main():
    """メイン関数"""
    parser = argparse.ArgumentParser(description="SF小説企画書生成システム")
    parser.add_argument("--filename", help="ディレクトリ内のあらすじファイル名")
    parser.add_argument("--model", help="全エージェント共通のモデル名", default="gpt-4o-mini")
    parser.add_argument("--writer-model", help="作家エージェント専用のモデル名（未指定時は--modelを使用）")
    parser.add_argument("--creative-mode", action="store_true", help="原作を尊重せず爆発的アイデアで大胆に変更するモード")
    parser.add_argument("--early-eval", action="store_true", help="1ターン目から編集者評価を実行（テスト用）")

    args = parser.parse_args()

    # 作家エージェント用モデルが指定されていない場合は共通モデルを使用
    writer_model = args.writer_model if args.writer_model else args.model

    generator = ProposalGenerator(args.model, writer_model, args.creative_mode, args.early_eval)
    asyncio.run(generator.process(args.filename))


if __name__ == "__main__":
    main()
