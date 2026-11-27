"""Test harness shim.

Finding #0: agents/specialized_agents.py imports PydanticOutputParser from
`langchain.output_parsers` but never uses it. That module no longer exists in
langchain 1.x, so the import crashes on a fresh install. We register a stub so
the original code can be tested unchanged. Fix in the real repo: delete the import.
"""
import sys, types
if "langchain.output_parsers" not in sys.modules:
    stub = types.ModuleType("langchain.output_parsers")
    class PydanticOutputParser:  # noqa: D401 - stub only
        pass
    stub.PydanticOutputParser = PydanticOutputParser
    sys.modules["langchain.output_parsers"] = stub
sys.path.insert(0, __file__.rsplit("/", 1)[0])
