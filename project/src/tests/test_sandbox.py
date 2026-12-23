import pytest

from ..tools.python_sandbox import run_sandbox
from ..agent.sandbox_ext import run_math_sandbox


def test_isolated_extensions():
    code = """import numpy as np
import sympy as s
from fractions import Fraction
from decimal import Decimal
def shift(n: int, amount: int = -1) -> int:
    return n + amount
x=s.Symbol('x',positive=True)
m=s.diag(1,2)
a=np.array([[1,2]],dtype='float64')
assert np.linalg.norm(a,ord='fro')>2 and np.einsum('ij->ji',a).size==2
assert a.ndim==2 and a.flatten().argmax()==1
assert s.Piecewise((1,x>0),(2,True))==1
assert s.Rational('1/3')*3==1 and Fraction('1/3')*3==1 and Decimal('1.2')>1
assert m.rank()==2 and len(m.eigenvals())==2 and x.is_positive
assert s.Eq(x,3).lhs==x and (x+1).coeff(x)==1
assert ' '.join(' a b '.strip().replace('a','c').split())=='c b'
print('=== VAR_MAP ===')
print('x')
print('=== RESULT ===')
print(shift(3))
print('=== PLOT_DATA_JSON ===')
print('{}')"""
    assert run_math_sandbox(code).result_block == "2"
    assert run_sandbox(code).exit_code == 2


@pytest.mark.parametrize("code", [
    "import os", "open('x')", "import socket", "import subprocess", "eval('1')", "print(int.__class__)",
    "def f(x: print(1)): return x", "def f(x=print(1)): return x", "import numpy as n\nn.load('x')",
    "import sympy as s\ns.simplify('x'+'+1')", "import sympy as s\ns.Rational('x+1')",
    "import sympy as s\ns.Matrix([['x']])", "import numpy as n\nimport sympy as s\ns.Matrix(n.array(['x']))",
])
def test_security(code):
    assert run_math_sandbox(code).exit_code in (1,2)
