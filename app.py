from __future__ import annotations

import asyncio
from dataclasses import dataclass

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel


@dataclass
class SynopsisState:
    synopsis: str
    turn: int = 0


academic_agent = Agent(TestModel(custom_output_text="[academic improved]"))
editorial_agent = Agent(TestModel(custom_output_text="[editorial improved]"))
author_agent = Agent(TestModel(custom_output_text="[author improved]"))


ASYNC_AGENTS = (academic_agent, editorial_agent, author_agent)


async def refine_synopsis(state: SynopsisState) -> str:
    for agent in ASYNC_AGENTS:
        result = await agent.run(state.synopsis)
        state.turn += 1
        state.synopsis += f" {result.output}"
    return state.synopsis


if __name__ == "__main__":
    input_synopsis = (
        "西暦2134年、気候崩壊後の地球では、人類の生存圏は赤道直下のドーム都市に限",
        "られていた。若き民俗学者ナオは、辺境に残された“語り部”の村を調査する中で",
        "人類文明の存続を揺るがす神話的記録と遭遇する。",
    )
    state = SynopsisState("".join(input_synopsis))
    result = asyncio.run(refine_synopsis(state))
    print("--- Refined Synopsis ---")
    print(result)
