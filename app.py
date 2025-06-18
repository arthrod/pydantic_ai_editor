from __future__ import annotations

import asyncio

from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIModel

load_dotenv()

editorial_agent = Agent(
    OpenAIModel("gpt-4o-mini"),
    output_type=bool,
    system_prompt="あなたはプロの編集者です。入力されたあらすじがリライトが必要かを判定してください。",
)


async def needs_rewrite(synopsis: str) -> bool:
    result = await editorial_agent.run(synopsis)
    return result.output


if __name__ == "__main__":
    input_synopsis = (
        "西暦2134年、気候崩壊後の地球では、人類の生存圏は赤道直下のドーム都市に限",
        "られていた。若き民俗学者ナオは、辺境に残された「語り部」の村を調査する中で",
        "人類文明の存続を揺るがす神話的記録と遭遇する。",
    )
    synopsis = "".join(input_synopsis)
    result = asyncio.run(needs_rewrite(synopsis))
    print(f"--- Rewrite needed: {result} ---")
