from __future__ import annotations

import asyncio
from dataclasses import dataclass

from pydantic_graph import BaseNode, End, Graph, GraphRunContext


@dataclass
class SynopsisState:
    synopsis: str
    turn: int = 0


class Decide(BaseNode[SynopsisState, None, str]):
    async def run(self, ctx: GraphRunContext[SynopsisState, None]) -> Academic | Editorial | Author | End[str]:
        if ctx.state.turn >= 3:
            return End(ctx.state.synopsis)
        ctx.state.turn += 1
        if ctx.state.turn == 1:
            return Academic()
        elif ctx.state.turn == 2:
            return Editorial()
        else:
            return Author()


class Academic(BaseNode[SynopsisState]):
    async def run(self, ctx: GraphRunContext[SynopsisState, None]) -> Decide:
        ctx.state.synopsis += " [academic improved]"
        return Decide()


class Editorial(BaseNode[SynopsisState]):
    async def run(self, ctx: GraphRunContext[SynopsisState, None]) -> Decide:
        ctx.state.synopsis += " [editorial improved]"
        return Decide()


class Author(BaseNode[SynopsisState]):
    async def run(self, ctx: GraphRunContext[SynopsisState, None]) -> Decide:
        ctx.state.synopsis += " [author improved]"
        return Decide()


graph = Graph(nodes=(Decide, Academic, Editorial, Author))


if __name__ == "__main__":
    input_synopsis = (
        "西暦2134年、気候崩壊後の地球では、人類の生存圏は赤道直下のドーム都市に限"
        "られていた。若き民俗学者ナオは、辺境に残された“語り部”の村を調査する中で、"
        "人類文明の存続を揺るがす神話的記録と遭遇する。"
    )
    state = SynopsisState(input_synopsis)
    result = asyncio.run(graph.run(Decide(), state=state))
    print("--- Refined Synopsis ---")
    print(result.output)
