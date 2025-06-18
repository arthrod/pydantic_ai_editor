import asyncio
import unittest

from app import SynopsisState, graph, Decide


class TestGraph(unittest.TestCase):
    def test_graph_runs(self) -> None:
        state = SynopsisState("hello")
        result = asyncio.run(graph.run(Decide(), state=state))
        self.assertEqual(
            result.output,
            "hello [academic improved] [editorial improved] [author improved]",
        )
        self.assertEqual(state.turn, 3)


if __name__ == "__main__":
    unittest.main()
