from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIModel

load_dotenv()

# Agents
writer_agent = Agent(
    OpenAIModel("gpt-4o-mini"),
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

academic_agent = Agent(
    OpenAIModel("gpt-4o-mini"),
    output_type=str,
    system_prompt="あなたは民俗学・社会学の専門家です。企画書を読み、学術的観点から追加できるアイデアや深みを提供してください。文化的背景、社会構造、人類学的視点を含めて具体的な提案をしてください。",
)

sf_fan_agent = Agent(
    OpenAIModel("gpt-4o-mini"),
    output_type=str,
    system_prompt="あなたは経験豊富なSFファンです。企画書を批評し、SF作品としての魅力、独創性、設定の面白さ、読者が引き込まれる要素について評価と改善提案をしてください。",
)

editorial_agent = Agent(
    OpenAIModel("gpt-4o-mini"),
    output_type=bool,
    system_prompt="あなたはプロの編集者です。企画書を厳しく評価し、プロの小説として出版できる品質に達しているかを判定してください。これ以上のリライトが必要かどうかをbooleanで返してください。",
)


async def create_initial_proposal(synopsis: str) -> str:
    """あらすじを企画書に変換"""
    result = await writer_agent.run(synopsis)
    return result.output


async def get_academic_feedback(proposal: str) -> str:
    """学者からのフィードバック取得"""
    result = await academic_agent.run(proposal)
    return result.output


async def get_sf_critique(proposal: str) -> str:
    """SFファンからの批評取得"""
    result = await sf_fan_agent.run(proposal)
    return result.output


async def revise_proposal(proposal: str, academic_feedback: str, sf_critique: str) -> str:
    """フィードバックを反映して企画書を改訂"""
    prompt = f"""以下の企画書を、学者とSFファンの意見を参考に改訂してください。感情の導線に特に注意してください。

【現在の企画書】
{proposal}

【学者の意見】
{academic_feedback}

【SFファンの批評】
{sf_critique}

改訂版の企画書を同じフォーマットで出力してください。"""

    print("企画書改訂のためのプロンプト: ")
    print(prompt)
    print("\n=== 企画書改訂中 ===")
    result = await writer_agent.run(prompt)
    return result.output


async def needs_rewrite(proposal: str) -> bool:
    """編集者による最終判定"""
    result = await editorial_agent.run(proposal)
    return result.output


def save_proposal(content: str, filename: str, version: int) -> None:
    """企画書をファイルに保存"""
    output_path = Path(f"filename.{version}")
    output_path.write_text(content, encoding="utf-8")
    print(f"企画書を保存しました: {output_path}")


async def process_synopsis(filename: str) -> None:
    """あらすじファイルを処理するメイン関数"""
    # あらすじファイルを読み込み
    synopsis_path = Path(filename)
    if not synopsis_path.exists():
        print(f"エラー: ファイル '{synopsis_path}' が見つかりません")
        return

    synopsis = synopsis_path.read_text(encoding="utf-8").strip()
    print(f"あらすじを読み込みました: {synopsis_path}")

    # 初期企画書作成
    print("\n=== 初期企画書作成中 ===")
    proposal = await create_initial_proposal(synopsis)
    save_proposal(proposal, filename, 0)

    # 最大3ターンのループ
    for turn in range(1, 4):
        print(f"\n=== ターン {turn} 開始 ===")

        # 学者とSFファンからのフィードバック
        print("学者の意見を取得中...")
        academic_feedback = await get_academic_feedback(proposal)

        print("SFファンの批評を取得中...")
        sf_critique = await get_sf_critique(proposal)

        # 企画書改訂
        print("企画書を改訂中...")
        proposal = await revise_proposal(proposal, academic_feedback, sf_critique)
        save_proposal(proposal, filename, turn)

        # 編集者による判定
        if turn > 2:
            print("編集者による判定中...")
            needs_revision = await needs_rewrite(proposal)
        else:
            needs_revision = False

        if not needs_revision:
            print(f"✅ 編集者承認！ターン {turn} で完了しました。")
            break
        else:
            print(f"📝 リライトが必要です。ターン {turn + 1} に進みます...")
            if turn == 3:
                print("⚠️  3ターン達成。これ以上のリライトはありません。")


def main():
    parser = argparse.ArgumentParser(description="SF小説企画書生成システム")
    parser.add_argument("filename", help="data/ディレクトリ内のあらすじファイル名")

    args = parser.parse_args()

    asyncio.run(process_synopsis(args.filename))


if __name__ == "__main__":
    main()
