"""Fixed Countdown verifier, expression classes, rewards, and evaluation metrics."""
import ast
import math
import re
from collections import Counter
from fractions import Fraction
from functools import lru_cache

MAX_CHARS = 512  # A response must contain exactly one expression.
MAX_AST_NODES = 64
NS = (1, 2, 4, 8, 16, 32)


def canonical(op, left, right):
    if op in ('+', '*'):
        children = []
        for child in (left, right):
            children.extend(child[1:] if child[0] == op else (child,))
        return (op, *sorted(children, key=repr))
    return (op, left, right)


def verify(text, nums, target):
    """Returns (correct, canonical_signature_or_None, reason).

    Only integer leaves and binary + - * / are allowed. Negative and rational
    INTERMEDIATE values are allowed. Unary signs, decimals, //, **, and prose
    are rejected. No Python eval or symbolic simplification is used.
    """
    text = text.strip()
    if not text or len(text) > MAX_CHARS or not re.fullmatch(r'[0-9+*/()\s-]+', text):
        return False, None, 'format'
    leaves = []
    try:
        root = ast.parse(text, mode='eval')
        if sum(1 for _ in ast.walk(root)) > MAX_AST_NODES:
            return False, None, 'format'

        def visit(node):
            if isinstance(node, ast.Constant) and type(node.value) is int:
                if not 0 <= node.value <= 10000:
                    raise ValueError('number')
                leaves.append(node.value)
                return Fraction(node.value), ('n', node.value)
            if not isinstance(node, ast.BinOp):
                raise ValueError('operator')
            op = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.Div: '/'}.get(type(node.op))
            if op is None:
                raise ValueError('operator')
            a, sa = visit(node.left)
            b, sb = visit(node.right)
            if op == '+': value = a + b
            elif op == '-': value = a - b
            elif op == '*': value = a * b
            else: value = a / b
            return value, canonical(op, sa, sb)

        value, sig = visit(root.body)
        if Counter(leaves) != Counter(nums):
            return False, None, 'numbers'
        if value != Fraction(target):
            return False, None, 'wrong_value'
        return True, sig, 'correct'
    except ZeroDivisionError:
        return False, None, 'division_by_zero'
    except (SyntaxError, ValueError, TypeError, RecursionError, OverflowError):
        return False, None, 'format'


def group_statistics(signatures, method='coverage'):
    """None denotes an incorrect response, never an incorrect-solution class."""
    B = len(signatures)
    assert B >= 3
    counts = Counter(s for s in signatures if s is not None)
    c = [float(s is not None) for s in signatures]
    ell = [(counts[s] - 1) / (B - 1) if s is not None else 0. for s in signatures]
    cbar, lbar = math.fsum(c) / B, math.fsum(ell) / B
    if method == 'coverage':
        A = [B / (B - 1) * (u - cbar) - B / (B - 2) * (v - lbar) for u, v in zip(c, ell)]
    elif method == 'matched':
        A = [B / (B - 1) * (u - cbar) for u in c]
    elif method == 'binary':
        std = math.sqrt(sum((u - cbar)**2 for u in c) / (B - 1))
        A = [(u - cbar) / (std + 1e-4) for u in c]
    elif method == 'naive':
        A = [(u - v) - (cbar - lbar) for u, v in zip(c, ell)]
    else:
        raise ValueError(method)
    assert abs(sum(A)) < 1e-8
    return A, {'q': cbar, 'collision': lbar, 'J': cbar - lbar / 2,
               'h_mean': cbar - lbar, 'unique': len(counts),
               'all_wrong': float(not counts), 'all_correct': float(all(c)),
               'zero_advantage': float(all(abs(a) < 1e-10 for a in A))}


def metrics(signatures):
    M = len(signatures)
    counts = Counter(s for s in signatures if s is not None)
    C = sum(counts.values())
    out = {'q': C / M, 'C': C, 'M': M, 'unique': len(counts),
           'kappa': sum(n * (n - 1) for n in counts.values()) / (C * (C - 1)) if C >= 2 else None}
    for N in NS:
        if N > M: continue
        def miss(n):
            return math.comb(M - n, N) / math.comb(M, N) if M - n >= N else 0.
        out[f'D{N}'] = sum(1 - miss(n) for n in counts.values())
        out[f'pass{N}'] = 1 - miss(C)
    return out


def solutions(nums, target, all_classes=False):
    """Subset DP. One witness per value is sufficient unless enumerating K_x.

    all_classes=True stores EVERY canonical signature per rational value.
    Used only for held-out analysis; train rewards never see this dictionary.
    """
    @lru_cache(None)
    def solve(mask):
        if mask & (mask - 1) == 0:
            n = nums[mask.bit_length() - 1]
            return {(Fraction(n), ('n', n) if all_classes else None): str(n)}
        out = {}
        sub = (mask - 1) & mask
        while sub:
            other = mask ^ sub
            if sub < other:
                for (a, sa), ea in solve(sub).items():
                    for (b, sb), eb in solve(other).items():
                        cases = [('+', a + b, sa, sb, ea, eb), ('*', a * b, sa, sb, ea, eb),
                                 ('-', a - b, sa, sb, ea, eb), ('-', b - a, sb, sa, eb, ea)]
                        if b: cases.append(('/', a / b, sa, sb, ea, eb))
                        if a: cases.append(('/', b / a, sb, sa, eb, ea))
                        for op, v, s1, s2, e1, e2 in cases:
                            sig = canonical(op, s1, s2) if all_classes else None
                            out.setdefault((v, sig), f'({e1}{op}{e2})')
            sub = (sub - 1) & mask
        return out
    found = {s: e for (v, s), e in solve((1 << len(nums)) - 1).items() if v == target}
    return found if all_classes else next(iter(found.values()), None)


def prompt(row):
    return [{'role': 'user', 'content':
        f'Use all these numbers exactly once: {row["nums"]}. Target: {row["target"]}. '
        'Use only binary +, -, *, / and parentheses. Intermediate values may be '
        'negative or fractional. Output exactly one arithmetic expression. '
        'No explanation, equals sign, code fence, or answer tags.'}]
