import asyncio
import unittest

from app import SynopsisState, refine_synopsis


class TestGraph(unittest.TestCase):
    def test_graph_runs(self) -> None:
        state = SynopsisState("hello")
        result = asyncio.run(refine_synopsis(state))
        self.assertEqual(
            result,
            "hello [academic improved] [editorial improved] [author improved]",
        )
        self.assertEqual(state.turn, 3)


if __name__ == "__main__":
    unittest.main()
