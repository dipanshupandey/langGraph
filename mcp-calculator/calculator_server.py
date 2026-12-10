from typing import Literal
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("calculator")


@mcp.tool()
def calculate(operation: Literal["add", "subtract", "multiply", "divide"], a: float, b: float) -> str:
    """Perform one basic arithmetic operation on two numbers.
    Supported operations: add, subtract, multiply, divide."""
    if operation == "add":
        return str(a + b)
    if operation == "subtract":
        return str(a - b)
    if operation == "multiply":
        return str(a * b)
    if b == 0:
        return "Error: division by zero"
    return str(a / b)


if __name__ == "__main__":
    mcp.run(transport="stdio")