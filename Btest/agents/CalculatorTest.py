"""Btest for `agents.nodes.calculator`: arithmetic worked out exactly,
and nothing but arithmetic.

1. Sums come out exact - decimals, money to the paisa, rounding half up
   - as plain digits.
2. Anything not arithmetic - a name, an import, an attribute, a string,
   a call of another function - is refused with what was wrong, and so
   is a sum too long, too large, or that cannot be worked out.
3. A chat model node binds the calculator only when its config says so,
   and is told then, after its prompt, to work every sum out with it; a
   call of a tool it was not given is answered as none.

    uv run pytest Btest/agents -q
"""

import asyncio

import pytest
from ChatModelNodeTest import builtModels, reserveReply  # noqa: F401

from agents.nodeManager import NodeManager
from agents.nodes.calculator import (
    CALCULATOR_ABOUT,
    CALCULATOR_TOOL,
    MAX_EXPRESSION_LENGTH,
    calculate,
)


class TestCalculate:
    @pytest.mark.parametrize(
        ("expression", "value"),
        [
            ("2 + 3 * 4", "14"),
            ("0.1 + 0.2", "0.3"),
            ("(2 * 1999 + 1499) * 0.9", "4947.3"),
            ("3 * 1999 * (1 - 0.15)", "5097.45"),
            ("10 / 4", "2.5"),
            ("10 / 3", "3.3333333333"),
            ("round(2.675, 2)", "2.68"),
            ("round(1999 * 0.85)", "1699"),
            ("2 ** 10", "1024"),
            ("-5 + 2", "-3"),
            ("max(1999, 2999) - min(5, 3)", "2996"),
            ("abs(-12.5)", "12.5"),
            ("7 // 2", "3"),
            ("7 % 3", "1"),
            ("1e3 * 2", "2000"),
            ("1 - 1", "0"),
            ("1000 * 1.01 ** 120", "3300.3868945737"),
            ("2 ** 0.5", "1.4142135624"),
        ],
    )
    def testASumComesOutExactAsPlainDigits(self, expression, value):
        assert calculate(expression) == value

    @pytest.mark.parametrize(
        "expression",
        [
            "__import__('os').system('dir')",
            "__import__('os')",
            "open('server.env')",
            "print(1)",
            "eval('1 + 1')",
            "open('server.env').read()",
            "().__class__.__bases__",
            "x + 1",
            "'a' * 3",
            "True + 1",
            "1,999 * 3",
            "15%",
            "lambda: 1",
            "[1, 2]",
            "round(1, 2, 3)",
            "round(1.5, 0.5)",
            "abs(1, 2)",
            "max()",
            "",
        ],
    )
    def testAnythingButArithmeticIsRefused(self, expression):
        assert calculate(expression).startswith("Error: ")

    @pytest.mark.parametrize(
        "expression",
        [
            "1 / 0",
            "2 ** 1000",
            "9 ** 9 ** 9",
            "99999999999 * 99999999999 * 99999999999",
            "1e999",
            "(-8) ** 0.5",
            "1" + " + 1" * MAX_EXPRESSION_LENGTH,
        ],
    )
    def testASumThatCannotBeWorkedOutIsRefused(self, expression):
        assert calculate(expression).startswith("Error: ")

    def testARefusalSaysWhatWasWrong(self):
        assert "not arithmetic" in calculate("x + 1")
        assert "division by zero" in calculate("1 / 0")


class TestOnAChatModelNode:
    def testItIsBoundOnlyWhenTheConfigSaysSo(self, builtModels):
        withIt = reserveReply(NodeManager(), calculator=True)
        without = reserveReply(NodeManager())

        assert withIt.toolsOf() == [CALCULATOR_TOOL]
        assert without.toolsOf() == []
        assert withIt.systemPrompt.endswith(f"\n\n{CALCULATOR_ABOUT}")
        assert CALCULATOR_ABOUT not in without.systemPrompt

    def testACallOfItIsWorkedOut(self, builtModels):
        node = reserveReply(NodeManager(), calculator=True)
        call = {
            "name": "calculate",
            "args": {"expression": "2 * 1999 + 1499"},
            "id": "calc-1",
        }

        assert asyncio.run(node._callTool(call)) == "5497"

    def testACallOfAToolNotGivenIsAnsweredAsNone(self, builtModels):
        node = reserveReply(NodeManager())
        call = {
            "name": "calculate",
            "args": {"expression": "1 + 1"},
            "id": "calc-1",
        }

        assert asyncio.run(node._callTool(call)).startswith("No tool")
