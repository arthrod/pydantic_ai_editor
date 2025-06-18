from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
from typing import Tuple

from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIModel

load_dotenv()


# ログ設定
def setup_logger():
    """ログ設定を初期化"""
    logger = logging.getLogger("proposal_generator")
    logger.setLevel(logging.INFO)

    # ファイルハンドラー
    file_handler = logging.FileHandler("logs/app.log", encoding="utf-8")
    file_handler.setLevel(logging.INFO)

    # フォーマッター
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    return logger


logger = setup_logger()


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
それぞれ最低2行ずつの短い段落で、物語の主要な出来事を説明してください。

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
            system_prompt="あなたは民俗学・社会学の専門家です。企画書を熟読し、学術的観点から追加できるアイデアや深みを提供してください。文化的背景、社会構造、人類学的視点を含めて具体的な提案を批評的に行ってください。",
        )

    def _create_sf_fan_agent(self) -> Agent:
        """SFファンエージェントを作成"""
        return Agent(
            OpenAIModel(self.model_name),
            output_type=str,
            system_prompt="あなたは経験豊富なSFファンです。企画書を熟読し、SF作品としての魅力、独創性、設定の面白さ、読者が引き込まれる要素について強く批判的に改善提案をしてください。",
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
        logger.info("=== 作家エージェント：初期企画書作成 ===")
        logger.info(f"入力あらすじ:\n{synopsis}")

        result = await self.writer_agent.run(synopsis)
        output = result.output

        logger.info(f"作家エージェント出力:\n{output}")
        return output

    async def get_feedback(self, proposal: str) -> Tuple[str, str]:
        """学者とSFファンからフィードバックを取得"""
        print("学者の意見を取得中...")
        logger.info("=== 学者エージェント：フィードバック取得 ===")
        logger.info(f"入力企画書:\n{proposal}")

        academic_result = await self.academic_agent.run(proposal)
        academic_feedback = academic_result.output
        logger.info(f"学者エージェント出力:\n{academic_feedback}")

        print("SFファンの批評を取得中...")
        logger.info("=== SFファンエージェント：批評取得 ===")
        logger.info(f"入力企画書:\n{proposal}")

        sf_result = await self.sf_fan_agent.run(proposal)
        sf_critique = sf_result.output
        logger.info(f"SFファンエージェント出力:\n{sf_critique}")

        return academic_feedback, sf_critique

    async def revise_proposal(self, proposal: str, academic_feedback: str, sf_critique: str) -> str:
        """フィードバックを反映して企画書を改訂"""
        prompt = f"""以下の企画書を、学者とSFファンの意見を参考に改訂してください。感情の導線に特に注意してください。

【現在の企画書】
{proposal}

【学者の意見】
{academic_feedback}

【SFファンの批評】
{sf_critique}

改訂版の企画書を同じフォーマットで出力してください。アウトラインについてはより適切なサイズに膨らませてください。"""

        logger.info("=== 作家エージェント：企画書改訂 ===")
        logger.info(f"改訂プロンプト:\n{prompt}")

        result = await self.writer_agent.run(prompt)
        output = result.output

        logger.info(f"作家エージェント改訂出力:\n{output}")
        return output

    async def evaluate_proposal(self, proposal: str) -> bool:
        """編集者による企画書評価"""
        logger.info("=== 編集者エージェント：企画書評価 ===")
        logger.info(f"評価対象企画書:\n{proposal}")

        result = await self.editorial_agent.run(proposal)
        output = result.output

        logger.info(f"編集者エージェント評価結果: {output}")
        return output


class FileManager:
    """ファイル操作を管理するクラス"""

    @staticmethod
    def load_synopsis(filename: str) -> str:
        """あらすじファイルを読み込み"""
        synopsis_path = Path(filename)
        if not synopsis_path.exists():
            error_msg = f"ファイル '{synopsis_path}' が見つかりません"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)

        synopsis = synopsis_path.read_text(encoding="utf-8").strip()
        print(f"あらすじを読み込みました: {synopsis_path}")
        logger.info(f"あらすじファイル読み込み完了: {synopsis_path}")
        logger.info(f"読み込んだあらすじ:\n{synopsis}")
        return synopsis

    @staticmethod
    def save_proposal(content: str, filename: str, version: int) -> None:
        """企画書をファイルに保存"""
        output_path = Path(f"{filename}.{version}")
        output_path.write_text(content, encoding="utf-8")
        print(f"企画書を保存しました: {output_path}")
        logger.info(f"企画書ファイル保存完了: {output_path}")
        logger.info(f"保存した企画書内容:\n{content}")


class ProposalGenerator:
    """企画書生成の全体プロセスを管理"""

    def __init__(self, model_name: str, early_evaluation: bool = False):
        self.workflow = ProposalWorkflow(model_name)
        self.file_manager = FileManager()
        self.early_evaluation = early_evaluation
        print(f"使用モデル: {model_name}")
        logger.info(f"ProposalGenerator初期化完了 - モデル: {model_name}, 早期評価: {early_evaluation}")

    async def process(self, filename: str) -> None:
        """あらすじファイルを処理して企画書を生成"""
        logger.info(f"企画書生成プロセス開始 - ファイル: {filename}")
        try:
            # あらすじを読み込み
            synopsis = self.file_manager.load_synopsis(filename)

            # 初期企画書作成
            proposal = await self._create_initial_proposal(synopsis, filename)

            # 最大3ターンの改善ループ
            await self._improvement_loop(proposal, filename)

            logger.info("企画書生成プロセス正常終了")

        except FileNotFoundError as e:
            error_msg = f"エラー: {e}"
            print(error_msg)
            logger.error(error_msg)
        except Exception as e:
            error_msg = f"予期しないエラーが発生しました: {e}"
            print(error_msg)
            logger.error(error_msg, exc_info=True)

    async def _create_initial_proposal(self, synopsis: str, filename: str) -> str:
        """初期企画書を作成"""
        print("\n=== 初期企画書作成中 ===")
        proposal = await self.workflow.create_initial_proposal(synopsis)
        self.file_manager.save_proposal(proposal, filename, 0)
        return proposal

    async def _improvement_loop(self, proposal: str, filename: str) -> None:
        """改善ループを実行"""
        logger.info("改善ループ開始")
        for turn in range(1, 4):
            print(f"\n=== ターン {turn} 開始 ===")
            logger.info(f"=== ターン {turn} 開始 ===")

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
                    logger.info(f"編集者承認によりターン {turn} で完了")
                    break
                else:
                    if turn == 3:
                        print("⚠️ 3ターン達成。これ以上のリライトはありません。")
                        logger.info("3ターン達成により終了")
                    else:
                        print(f"📝 リライトが必要です。ターン {turn + 1} に進みます...")
                        logger.info(f"リライト必要によりターン {turn + 1} に進行")
            else:
                print(f"✅ ターン {turn} 完了。次のターンに進みます。")
                logger.info(f"ターン {turn} 完了")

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
