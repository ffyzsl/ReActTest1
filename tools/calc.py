
import re


def calculate(what):
    # 只允许：数字、空格、+、-、*、/、.、(、)
    if not re.match(r'^[\d\s+\-*/().]+$', what):
        raise ValueError(f"Invalid expression: {what}")
    # 禁掉 __builtins__ 防止执行任意代码
    return eval(what, {"__builtins__": {}}, {})