"""Arithmetic a chat model hands off: an expression worked out exactly,
in Python - and only arithmetic.

    calculate("(2 * 1999 + 1499) * 0.9")     # "4947.3"
    calculate("__import__('os')")            # "Error: ..."

A chat model is weak at sums: a total of three packages, a discount, a
price per person. A chat model node whose config has `calculator: true`
binds CALCULATOR_TOOL and is told, CALCULATOR_ABOUT, to work out every
sum with it - one call per step, when a step needs the last one's
result - and only with figures it was given or found, never invented.

The expression is read with `ast`, never run with `eval`: numbers, the
operators `+ - * / // % **`, brackets, a sign, and the functions
`round`, `abs`, `min` and `max` - nothing else. A name, a string, an
attribute, any other call or a syntax error is refused, with what was
wrong, for the model to write it again. The numbers are decimals, so
0.1 + 0.2 is 0.3 and money comes out to the paisa; a result is plain
digits, never an exponent, to at most RESULT_PLACES decimal places, and
`round` rounds half up, as a price does.

Limits keep a calculation small: MAX_EXPRESSION_LENGTH characters, and
a number of MAX_DIGITS digits at most before the point - a power too,
worked out at once, however large its exponent, and refused if it
comes out larger.
"""

import ast
import decimal
import operator
from decimal import ROUND_HALF_UP, Decimal

# The tool a chat model calls to work a sum out, in LangChain's format.
CALCULATOR_TOOL_NAME = "calculate"
CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": CALCULATOR_TOOL_NAME,
        "description": (
            "Work out an arithmetic expression exactly, in Python syntax: "
            "numbers, + - * / // % ** and brackets, and round(x, digits), "
            "abs, min and max. Plain numbers only - no currency signs, "
            "units or thousands commas; a percentage as a fraction, 15% "
            "as 0.15. One expression may hold a whole calculation; for a "
            "step that needs a result, call again with it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The arithmetic, as (2 * 1999 + 1499) * 0.9",
                }
            },
            "required": ["expression"],
        },
    },
}
# What a chat model with the calculator is told, after its prompt.
CALCULATOR_ABOUT = (
    "Never do arithmetic yourself. For every sum - a total, a discount, a "
    "price per person, a difference, however simple - call "
    f"{CALCULATOR_TOOL_NAME}, step by step when one result feeds the "
    "next, and give the figure it returns. Calculate only with figures "
    "the customer gave or a search found - never one you made up or "
    "guessed. If a figure you need is missing, say you don't know it: "
    "that is always better than inventing one."
)

MAX_EXPRESSION_LENGTH = 500
MAX_DIGITS = 30
RESULT_PLACES = 10
MAX_ROUND_PLACES = 10
# Decimal arithmetic: precise enough for MAX_DIGITS digits and their
# places, and an error - never an infinity or NaN - for what cannot be
# worked out.
CONTEXT = decimal.Context(
    prec=MAX_DIGITS + RESULT_PLACES + 4,
    traps=[
        decimal.DivisionByZero,
        decimal.InvalidOperation,
        decimal.Overflow,
    ],
)


class CalculationError(ValueError):
    """An expression that is not arithmetic, or cannot be worked out."""


def calculate(expression: str) -> str:
    """The value of `expression`, as plain digits; or why it could not be
    worked out, starting "Error:", for the model to read."""
    try:
        value = evaluate(expression)
    except CalculationError as error:
        return f"Error: {error}"
    return digitsOf(value)


def evaluate(expression: str) -> Decimal:
    """The value of `expression`, an arithmetic one.

    Raises:
        CalculationError: If it is not arithmetic, too long or too large,
            or cannot be worked out - a division by zero, say.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise CalculationError("give an expression to work out.")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise CalculationError(
            f"the expression is over {MAX_EXPRESSION_LENGTH} characters; "
            "work it out in steps."
        )
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        raise CalculationError(
            "not an arithmetic expression; write it in Python syntax, "
            "plain numbers only, a percentage as a fraction."
        ) from None
    try:
        with decimal.localcontext(CONTEXT):
            return checked(valueOf(tree.body))
    except decimal.DecimalException:
        raise CalculationError(
            "it cannot be worked out - a division by zero, or a number "
            "too large, say."
        ) from None
    except RecursionError:
        raise CalculationError("it is nested too deep.") from None


def valueOf(node: ast.AST) -> Decimal:
    """The value of an expression's node, if it is arithmetic."""
    if isinstance(node, ast.Constant):
        return numberOf(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPERATORS:
        left, right = valueOf(node.left), valueOf(node.right)
        return checked(BINARY_OPERATORS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPERATORS:
        return UNARY_OPERATORS[type(node.op)](valueOf(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in FUNCTIONS
        and not node.keywords
    ):
        values = [valueOf(arg) for arg in node.args]
        try:
            return checked(FUNCTIONS[node.func.id](*values))
        except TypeError:
            raise CalculationError(
                f"{node.func.id} does not take {len(values)} numbers."
            ) from None
    raise CalculationError(
        f"{ast.unparse(node)!r} is not arithmetic: only numbers, "
        "+ - * / // % **, brackets, round, abs, min and max."
    )


def numberOf(value: object) -> Decimal:
    """A number written in the expression, as a decimal: exactly as
    written, 0.1 as 0.1."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise CalculationError(f"{value!r} is not a number.")
    number = Decimal(str(value))
    if not number.is_finite():
        raise CalculationError(f"{value!r} is too large.")
    return checked(number)


def roundOf(value: Decimal, places: Decimal = Decimal(0)) -> Decimal:
    """`value` rounded half up to `places` decimal places, as a price is
    rounded."""
    if places != places.to_integral_value() or not (
        0 <= places <= MAX_ROUND_PLACES
    ):
        raise CalculationError(
            f"round to a whole number of places, 0 to {MAX_ROUND_PLACES}."
        )
    return value.quantize(Decimal(1).scaleb(-int(places)), ROUND_HALF_UP)


def oneOrMore(function):
    """`function` of one or more numbers, refused with none."""

    def ofNumbers(*values: Decimal) -> Decimal:
        if not values:
            raise CalculationError(f"{function.__name__} takes a number.")
        return function(values)

    return ofNumbers


def absoluteOf(*values: Decimal) -> Decimal:
    """The absolute value of one number."""
    if len(values) != 1:
        raise CalculationError("abs takes one number.")
    return abs(values[0])


def checked(value: Decimal) -> Decimal:
    """`value`, if it has MAX_DIGITS digits at most before the point."""
    if value.is_finite() and value != 0 and value.adjusted() >= MAX_DIGITS:
        raise CalculationError(
            f"a number is over {MAX_DIGITS} digits; it is too large."
        )
    return value


def digitsOf(value: Decimal) -> str:
    """`value` as plain digits: to RESULT_PLACES places at most, with no
    trailing zeros, and no exponent."""
    rounded = value.quantize(
        Decimal(1).scaleb(-RESULT_PLACES), ROUND_HALF_UP, context=CONTEXT
    )
    if rounded == 0:
        return "0"
    digits = format(rounded, "f")
    if "." in digits:
        digits = digits.rstrip("0").rstrip(".")
    return digits


BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
FUNCTIONS = {
    "round": roundOf,
    "abs": absoluteOf,
    "min": oneOrMore(min),
    "max": oneOrMore(max),
}
