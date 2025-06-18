from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Tuple

from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIModel

load_dotenv()


class ProposalWorkflow:
    """SF小説企画書生成ワークフロー"""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.writer_agent = self._create_writer_agent()
        self.academic_agent = self._create_academic_agent()
        self.sf_fan_agent = self._create_sf_fan_agent()
        self.editorial_agent = self._create_editorial_agent()

    def _create_writer_agent(self) -> Agent:
        """作家エージェントを作成"""
        return Agent(
            OpenAIModel(self.model_name),
            output_type=str,
            system_prompt="""あなたは経験豊富なSF作家です。あらすじを以下のフォーマットの企画書に変換してください。

## プレミス
もし(仮定)、(状況)になったら、(問いかけ)?

## ギミック

## 人物

## 日時

## タイトル

## デスクリプション / タグ

## アウトライン
### 関心を掴む
### 第1プロットポイント（テーマの提示・主人公の劇的な転回と強い動機づけ・ここまで最速で）
### 緊迫と期待
### 深まる混乱
### 第2プロットポイント（ゴールから最も遠いところで打開策を見つける）
### 解決

各セクションを具体的に記述し、物語の構造を明確にしてください。""",
        )

    def _create_academic_agent(self) -> Agent:
        """学者エージェントを作成"""
        return Agent(
            OpenAIModel(self.model_name),
            output_type=str,
            system_prompt="あなたは民俗学・社会学の専門家です。企画書を読み、学術的観点から追加できるアイデアや深みを提供してください。文化的背景、社会構造、人類学的視点を含めて具体的な提案をしてください。",
        )

    def _create_sf_fan_agent(self) -> Agent:
        """SFファンエージェントを作成"""
        return Agent(
            OpenAIModel(self.model_name),
            output_type=str,
            system_prompt="あなたは経験豊富なSFファンです。企画書を批評し、SF作品としての魅力、独創性、設定の面白さ、読者が引き込まれる要素について評価と改善提案をしてください。",
        )

    def _create_editorial_agent(self) -> Agent:
        """編集者エージェントを作成"""
        return Agent(
            OpenAIModel(self.model_name),
            output_type=bool,
            system_prompt="あなたはプロの編集者です。企画書を厳しく評価し、プロの小説として出版できる品質に達しているかを判定してください。これ以上のリライトが必要かどうかをbooleanで返してください。",
        )

    async def create_initial_proposal(self, synopsis: str) -> str:
        """あらすじから初期企画書を作成"""
        result = await self.writer_agent.run(synopsis)
        return result.output

    async def get_feedback(self, proposal: str) -> Tuple[str, str]:
        """学者とSFファンからフィードバックを取得"""
        print("学者の意見を取得中...")
        academic_feedback = await self.academic_agent.run(proposal)

        print("SFファンの批評を取得中...")
        sf_critique = await self.sf_fan_agent.run(proposal)

        return academic_feedback.output, sf_critique.output

    async def revise_proposal(self, proposal: str, academic_feedback: str, sf_critique: str) -> str:
        """フィードバックを反映して企画書を改訂"""
        prompt = f"""以下の企画書を、学者とSFファンの意見を参考に改訂してください。感情の導線に特に注意してください。

【現在の企画書】
{proposal}

【学者の意見】
{academic_feedback}

【SFファンの批評】
{sf_critique}

改訂版の企画書を同じフォーマットで出力してください。"""

        result = await self.writer_agent.run(prompt)
        return result.output

    async def evaluate_proposal(self, proposal: str) -> bool:
        """編集者による企画書評価"""
        result = await self.editorial_agent.run(proposal)
        return result.output


class FileManager:
    """ファイル操作を管理するクラス"""

    @staticmethod
    def load_synopsis(filename: str) -> str:
        """あらすじファイルを読み込み"""
        synopsis_path = Path(filename)
        if not synopsis_path.exists():
            raise FileNotFoundError(f"ファイル '{synopsis_path}' が見つかりません")

        synopsis = synopsis_path.read_text(encoding="utf-8").strip()
        print(f"あらすじを読み込みました: {synopsis_path}")
        return synopsis

    @staticmethod
    def save_proposal(content: str, filename: str, version: int) -> None:
        """企画書をファイルに保存"""
        output_path = Path(f"{filename}.{version}")
        output_path.write_text(content, encoding="utf-8")
        print(f"企画書を保存しました: {output_path}")


class ProposalGenerator:
    """企画書生成の全体プロセスを管理"""

    def __init__(self, model_name: str, early_evaluation: bool = False):
        self.workflow = ProposalWorkflow(model_name)
        self.file_manager = FileManager()
        self.early_evaluation = early_evaluation
        print(f"使用モデル: {model_name}")

    async def process(self, filename: str) -> None:
        """あらすじファイルを処理して企画書を生成"""
        try:
            # あらすじを読み込み
            synopsis = self.file_manager.load_synopsis(filename)

            # 初期企画書作成
            proposal = await self._create_initial_proposal(synopsis, filename)

            # 最大3ターンの改善ループ
            await self._improvement_loop(proposal, filename)

        except FileNotFoundError as e:
            print(f"エラー: {e}")
        except Exception as e:
            print(f"予期しないエラーが発生しました: {e}")

    async def _create_initial_proposal(self, synopsis: str, filename: str) -> str:
        """初期企画書を作成"""
        print("\n=== 初期企画書作成中 ===")
        proposal = await self.workflow.create_initial_proposal(synopsis)
        self.file_manager.save_proposal(proposal, filename, 0)
        return proposal

    async def _improvement_loop(self, proposal: str, filename: str) -> None:
        """改善ループを実行"""
        for turn in range(1, 4):
            print(f"\n=== ターン {turn} 開始 ===")

            # フィードバック取得
            academic_feedback, sf_critique = await self.workflow.get_feedback(proposal)

            # 企画書改訂
            print("企画書を改訂中...")
            proposal = await self.workflow.revise_proposal(proposal, academic_feedback, sf_critique)
            self.file_manager.save_proposal(proposal, filename, turn)

            # 編集者による評価
            evaluation_turn = 1 if self.early_evaluation else 2
            if turn >= evaluation_turn:
                needs_revision = await self._evaluate_proposal(proposal)
                if not needs_revision:
                    print(f"✅ 編集者承認！ターン {turn} で完了しました。")
                    break
                else:
                    if turn == 3:
                        print("⚠️ 3ターン達成。これ以上のリライトはありません。")
                    else:
                        print(f"📝 リライトが必要です。ターン {turn + 1} に進みます...")
            else:
                print(f"✅ ターン {turn} 完了。次のターンに進みます。")

    async def _evaluate_proposal(self, proposal: str) -> bool:
        """企画書を評価"""
        print("編集者による判定中...")
        return await self.workflow.evaluate_proposal(proposal)


def main():
    """メイン関数"""
    parser = argparse.ArgumentParser(description="SF小説企画書生成システム")
    parser.add_argument("--filename", help="ディレクトリ内のあらすじファイル名")
    parser.add_argument("--model", help="使用するモデルの名前", default="gpt-4o-mini")
    parser.add_argument("--early-eval", action="store_true", help="1ターン目から編集者評価を実行（テスト用）")

    args = parser.parse_args()

    generator = ProposalGenerator(args.model, args.early_eval)
    asyncio.run(generator.process(args.filename))


if __name__ == "__main__":
    main()
