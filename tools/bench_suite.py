#!/usr/bin/env python3
"""
Real-execution benchmark & continual-learning harness for Muse Glimmer 1.5 30B.

Evaluates 26 programmatically verified tasks across 3 suites (zero LLM-as-judge):
  - coding    (12 algorithmic Python tasks in isolated subprocess, 5s timeout)
  - reasoning (8 hard math & logic tasks, exact FINAL: <answer> extraction)
  - terminal  (6 TerminalBench-style sandbox bash tasks with strict verifiers)

Supports continual-learning integration (--learn-failures) against Glimmer-CL
endpoints (/cl/feedback and /cl/learn), side-by-side comparisons (--compare),
and full reference-solution verification (--self-test).
"""

from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

DEFAULT_URL = "http://127.0.0.1:8001"
RESULTS_DIR = Path(__file__).resolve().parent / "bench_results"
SUBPROCESS_TIMEOUT = 5.0
TERMINAL_TIMEOUT = 15.0


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CodingTask:
    task_id: str
    title: str
    prompt: str
    test_code: str
    reference_code: str
    forbidden_calls: tuple[str, ...] = ()
    forbidden_imports: tuple[str, ...] = ()


@dataclass
class ReasoningTask:
    task_id: str
    title: str
    prompt: str
    expected_display: str
    checker: Callable[[str], tuple[bool, str]]
    reference_response: str


@dataclass
class TerminalTask:
    task_id: str
    title: str
    prompt: str
    setup: Callable[[Path], dict[str, Any]]
    verify: Callable[[Path, dict[str, Any]], tuple[bool, str]]
    reference_script: str


# ---------------------------------------------------------------------------
# Suite A: Algorithmic Coding (12 tasks)
# ---------------------------------------------------------------------------

CODING_TASKS: list[CodingTask] = [
    CodingTask(
        task_id="lru_cache",
        title="O(1) LRU Cache",
        prompt=textwrap.dedent("""\
            Implement an O(1) `LRUCache` class in Python with the following interface:
            - `__init__(self, capacity: int)`: initializes the cache with non-negative `capacity`.
            - `get(self, key: int) -> int`: returns the value if `key` exists (and marks it as most recently used), otherwise returns `-1`.
            - `put(self, key: int, value: int) -> None`: inserts or updates `key` with `value` (marking it as most recently used). If adding a new key exceeds `capacity`, evict the least recently used key. If `capacity <= 0`, `put` does nothing and `get` always returns `-1`.

            Both `get` and `put` must run in O(1) average time.
            Return only a single ```python code block containing your implementation.
        """).strip(),
        reference_code=textwrap.dedent("""\
            from collections import OrderedDict

            class LRUCache:
                def __init__(self, capacity: int):
                    self.capacity = capacity
                    self.cache = OrderedDict()

                def get(self, key: int) -> int:
                    if key not in self.cache:
                        return -1
                    self.cache.move_to_end(key)
                    return self.cache[key]

                def put(self, key: int, value: int) -> None:
                    if self.capacity <= 0:
                        return
                    if key in self.cache:
                        self.cache.move_to_end(key)
                        self.cache[key] = value
                    else:
                        if len(self.cache) >= self.capacity:
                            self.cache.popitem(last=False)
                        self.cache[key] = value
        """).strip(),
        test_code=textwrap.dedent("""\
            import time

            c = LRUCache(2)
            assert c.get(1) == -1
            c.put(1, 10)
            c.put(2, 20)
            assert c.get(1) == 10       # 1 is MRU, 2 is LRU
            c.put(3, 30)                # evicts 2
            assert c.get(2) == -1
            assert c.get(3) == 30
            assert c.get(1) == 10       # 1 is MRU, 3 is LRU
            c.put(3, 300)               # update existing refreshes 3
            c.put(4, 40)                # evicts 1
            assert c.get(1) == -1
            assert c.get(3) == 300
            assert c.get(4) == 40

            # capacity 1
            c1 = LRUCache(1)
            c1.put(5, 50)
            assert c1.get(5) == 50
            c1.put(6, 60)
            assert c1.get(5) == -1
            assert c1.get(6) == 60
            c1.put(6, 66)
            assert c1.get(6) == 66

            # capacity 0
            c0 = LRUCache(0)
            c0.put(1, 1)
            assert c0.get(1) == -1

            # O(1) stress test
            t0 = time.monotonic()
            cb = LRUCache(1000)
            for i in range(40000):
                cb.put(i % 1500, i)
                _ = cb.get((i * 7) % 1500)
            assert time.monotonic() - t0 < 2.0, "LRU cache too slow (not O(1)?)"
            assert cb.get(99999) == -1
        """).strip(),
    ),
    CodingTask(
        task_id="expr_eval",
        title="Arithmetic Expression Evaluator (No eval)",
        forbidden_calls=("eval", "exec", "compile", "__import__", "literal_eval"),
        prompt=textwrap.dedent("""\
            Implement `eval_expr(expr: str) -> float` in Python to evaluate arithmetic expressions WITHOUT using `eval`, `exec`, `compile`, `__import__`, or `ast.literal_eval`.

            Requirements:
            - Support integers and floating-point numbers (e.g. `42`, `3.5`).
            - Support binary operators `+`, `-`, `*`, `/` with standard precedence (`*`, `/` before `+`, `-`, left-associative).
            - `/` performs standard floating-point division (e.g. `7 / 2 == 3.5`).
            - Support arbitrarily nested parentheses `(...)`.
            - Support unary `-` and unary `+`, including chained unary operators (`--5`, `-(3+4)`, `2*-3`, `(-2)*(-3)`).
            - Ignore arbitrary whitespace.

            Return only a single ```python code block containing your implementation.
        """).strip(),
        reference_code=textwrap.dedent("""\
            def eval_expr(expr: str) -> float:
                n = len(expr)
                pos = 0

                def skip_ws():
                    nonlocal pos
                    while pos < n and expr[pos].isspace():
                        pos += 1

                def parse_expr() -> float:
                    nonlocal pos
                    val = parse_term()
                    while True:
                        skip_ws()
                        if pos < n and expr[pos] in "+-":
                            op = expr[pos]
                            pos += 1
                            rhs = parse_term()
                            val = val + rhs if op == "+" else val - rhs
                        else:
                            break
                    return val

                def parse_term() -> float:
                    nonlocal pos
                    val = parse_factor()
                    while True:
                        skip_ws()
                        if pos < n and expr[pos] in "*/":
                            op = expr[pos]
                            pos += 1
                            rhs = parse_factor()
                            val = val * rhs if op == "*" else val / rhs
                        else:
                            break
                    return val

                def parse_factor() -> float:
                    nonlocal pos
                    skip_ws()
                    if pos >= n:
                        raise ValueError("Unexpected end of expression")
                    ch = expr[pos]
                    if ch == "+":
                        pos += 1
                        return parse_factor()
                    if ch == "-":
                        pos += 1
                        return -parse_factor()
                    if ch == "(":
                        pos += 1
                        val = parse_expr()
                        skip_ws()
                        if pos >= n or expr[pos] != ")":
                            raise ValueError("Missing closing parenthesis")
                        pos += 1
                        return val
                    start = pos
                    has_dot = False
                    while pos < n and (expr[pos].isdigit() or (expr[pos] == "." and not has_dot)):
                        if expr[pos] == ".":
                            has_dot = True
                        pos += 1
                    if pos == start:
                        raise ValueError(f"Unexpected char at {pos}: {expr[pos]!r}")
                    return float(expr[start:pos])

                result = parse_expr()
                skip_ws()
                if pos != n:
                    raise ValueError(f"Trailing input at {pos}: {expr[pos:]!r}")
                return result
        """).strip(),
        test_code=textwrap.dedent("""\
            import math

            assert math.isclose(eval_expr("2 + 3 * 4"), 14.0)
            assert math.isclose(eval_expr(" (2 + 3) * (4 - 1) "), 15.0)
            assert math.isclose(eval_expr("10 - 3 - 2"), 5.0)
            assert math.isclose(eval_expr("24 / 6 / 2"), 2.0)
            assert math.isclose(eval_expr("7 / 2"), 3.5)
            assert math.isclose(eval_expr("-5 + 3"), -2.0)
            assert math.isclose(eval_expr("--5"), 5.0)
            assert math.isclose(eval_expr("-(3 + 4) * -2"), 14.0)
            assert math.isclose(eval_expr("2 * -3 + 4 / -2"), -8.0)
            assert math.isclose(eval_expr("(((1.5 + 2.5) * 3) - 2) / 4"), 2.5)
            assert math.isclose(eval_expr(" +42 "), 42.0)
            assert math.isclose(eval_expr("(-2) * (-3)"), 6.0)
        """).strip(),
    ),
    CodingTask(
        task_id="merge_intervals",
        title="Merge & Insert Intervals",
        prompt=textwrap.dedent("""\
            Implement two Python functions:
            1. `merge_intervals(intervals: list[list[int]]) -> list[list[int]]`: merges all overlapping or touching intervals (e.g. `[1, 4]` and `[4, 5]` merge into `[1, 5]`). Input may be unsorted, empty, or contain negative values. Return sorted non-overlapping intervals without mutating the input list or its sublists.
            2. `insert_interval(intervals: list[list[int]], new_interval: list[int]) -> list[list[int]]`: given sorted non-overlapping `intervals`, inserts `new_interval` and merges any overlapping or touching intervals. Return sorted non-overlapping intervals without mutating inputs.

            Return only a single ```python code block containing your implementation.
        """).strip(),
        reference_code=textwrap.dedent("""\
            def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:
                if not intervals:
                    return []
                ordered = sorted((s, e) for s, e in intervals)
                merged = [[ordered[0][0], ordered[0][1]]]
                for s, e in ordered[1:]:
                    if s <= merged[-1][1]:
                        if e > merged[-1][1]:
                            merged[-1][1] = e
                    else:
                        merged.append([s, e])
                return merged

            def insert_interval(intervals: list[list[int]], new_interval: list[int]) -> list[list[int]]:
                ns, ne = new_interval[0], new_interval[1]
                result = []
                i = 0
                n = len(intervals)
                while i < n and intervals[i][1] < ns:
                    result.append([intervals[i][0], intervals[i][1]])
                    i += 1
                while i < n and intervals[i][0] <= ne:
                    ns = min(ns, intervals[i][0])
                    ne = max(ne, intervals[i][1])
                    i += 1
                result.append([ns, ne])
                while i < n:
                    result.append([intervals[i][0], intervals[i][1]])
                    i += 1
                return result
        """).strip(),
        test_code=textwrap.dedent("""\
            assert merge_intervals([]) == []
            assert merge_intervals([[5, 7]]) == [[5, 7]]
            assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]
            raw = [[8, 10], [1, 3], [2, 6], [15, 18]]
            assert merge_intervals(raw) == [[1, 6], [8, 10], [15, 18]]
            assert raw == [[8, 10], [1, 3], [2, 6], [15, 18]]
            assert merge_intervals([[-10, -2], [-5, 0], [0, 3], [5, 5]]) == [[-10, 3], [5, 5]]
            assert merge_intervals([[1, 10], [2, 3], [4, 8]]) == [[1, 10]]

            assert insert_interval([], [2, 5]) == [[2, 5]]
            assert insert_interval([[1, 3], [6, 9]], [2, 5]) == [[1, 5], [6, 9]]
            assert insert_interval([[1, 2], [3, 5], [6, 7], [8, 10], [12, 16]], [4, 8]) == [[1, 2], [3, 10], [12, 16]]
            assert insert_interval([[5, 7]], [1, 2]) == [[1, 2], [5, 7]]
            assert insert_interval([[1, 2]], [2, 3]) == [[1, 3]]
            assert insert_interval([[1, 2], [6, 8]], [10, 12]) == [[1, 2], [6, 8], [10, 12]]
        """).strip(),
    ),
    CodingTask(
        task_id="dijkstra_path",
        title="Dijkstra Shortest Path with Reconstruction",
        prompt=textwrap.dedent("""\
            Implement `dijkstra_path(n: int, edges: list[tuple[int, int, float]], src: int, dst: int) -> tuple[float, list[int]]` in Python.

            - The graph is directed with nodes `0` through `n - 1`.
            - Each edge `(u, v, w)` goes from `u` to `v` with non-negative weight `w` (may include 0-weight edges, parallel edges, and self-loops).
            - Return `(distance, path)` where `distance` is the shortest path length from `src` to `dst` and `path` is a valid list of node indices starting at `src` and ending at `dst` achieving that distance.
            - If `src == dst`, return `(0.0, [src])`.
            - If `dst` is unreachable from `src`, return `(float('inf'), [])`.

            Return only a single ```python code block containing your implementation.
        """).strip(),
        reference_code=textwrap.dedent("""\
            import heapq

            def dijkstra_path(n: int, edges: list[tuple[int, int, float]], src: int, dst: int) -> tuple[float, list[int]]:
                if src == dst:
                    return 0.0, [src]
                adj = [[] for _ in range(n)]
                for u, v, w in edges:
                    adj[u].append((v, w))
                dist = [float("inf")] * n
                parent = [-1] * n
                dist[src] = 0.0
                pq = [(0.0, src)]
                while pq:
                    d, u = heapq.heappop(pq)
                    if d > dist[u]:
                        continue
                    if u == dst:
                        break
                    for v, w in adj[u]:
                        nd = d + w
                        if nd < dist[v]:
                            dist[v] = nd
                            parent[v] = u
                            heapq.heappush(pq, (nd, v))
                if dist[dst] == float("inf"):
                    return float("inf"), []
                path = []
                cur = dst
                while cur != -1:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                return dist[dst], path
        """).strip(),
        test_code=textwrap.dedent("""\
            import math

            def check_path(edges, src, dst, expected_d, res):
                d, path = res
                if math.isinf(expected_d):
                    assert math.isinf(d) and d > 0 and path == []
                    return
                assert math.isclose(d, expected_d), f"Expected {expected_d}, got {d}"
                assert path[0] == src and path[-1] == dst
                best = {}
                for u, v, w in edges:
                    best[(u, v)] = min(best.get((u, v), float("inf")), w)
                total = 0.0
                for a, b in zip(path, path[1:]):
                    assert (a, b) in best, f"Invalid edge {(a, b)}"
                    total += best[(a, b)]
                assert math.isclose(total, expected_d)

            e1 = [(0, 1, 4), (0, 2, 1), (2, 1, 2), (1, 3, 1), (2, 3, 5)]
            check_path(e1, 0, 3, 4, dijkstra_path(4, e1, 0, 3))
            check_path(e1, 0, 0, 0, dijkstra_path(4, e1, 0, 0))
            check_path(e1, 3, 0, float("inf"), dijkstra_path(4, e1, 3, 0))

            # disconnected nodes
            e2 = [(0, 1, 2), (2, 3, 1)]
            check_path(e2, 0, 3, float("inf"), dijkstra_path(4, e2, 0, 3))

            # parallel edges, zero weights, self-loop
            e3 = [(0, 0, 0), (0, 1, 10), (0, 1, 2), (1, 2, 0), (2, 3, 3.5), (0, 3, 6)]
            check_path(e3, 0, 3, 5.5, dijkstra_path(4, e3, 0, 3))

            # single node
            check_path([], 0, 0, 0, dijkstra_path(1, [], 0, 0))
        """).strip(),
    ),
    CodingTask(
        task_id="toposort_cycle",
        title="Topological Sort with Cycle Detection",
        prompt=textwrap.dedent("""\
            Implement `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int] | None` in Python.

            - Nodes are integers `0` through `n - 1`.
            - Each directed edge `(u, v)` requires `u` to appear strictly before `v` in the returned order.
            - Return a list containing every node `0..n-1` exactly once satisfying all edges, or `None` if the graph contains a cycle (including self-loops).
            - Handle disconnected graphs, empty graphs, and duplicate edges.

            Return only a single ```python code block containing your implementation.
        """).strip(),
        reference_code=textwrap.dedent("""\
            from collections import deque

            def topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int] | None:
                adj = [[] for _ in range(n)]
                indeg = [0] * n
                for u, v in edges:
                    adj[u].append(v)
                    indeg[v] += 1
                q = deque(i for i in range(n) if indeg[i] == 0)
                order = []
                while q:
                    u = q.popleft()
                    order.append(u)
                    for v in adj[u]:
                        indeg[v] -= 1
                        if indeg[v] == 0:
                            q.append(v)
                return order if len(order) == n else None
        """).strip(),
        test_code=textwrap.dedent("""\
            def check_topo(n, edges, order):
                assert order is not None
                assert len(order) == n
                assert set(order) == set(range(n))
                pos = {node: i for i, node in enumerate(order)}
                for u, v in edges:
                    assert pos[u] < pos[v], f"{u} must precede {v} in {order}"

            assert topo_sort(0, []) == []
            check_topo(1, [], topo_sort(1, []))
            assert topo_sort(1, [(0, 0)]) is None

            e1 = [(5, 2), (5, 0), (4, 0), (4, 1), (2, 3), (3, 1)]
            check_topo(6, e1, topo_sort(6, e1))

            # duplicate edges
            e2 = [(0, 1), (0, 1), (1, 2), (0, 2)]
            check_topo(3, e2, topo_sort(3, e2))

            # cycle
            assert topo_sort(3, [(0, 1), (1, 2), (2, 0)]) is None
            # disconnected with cycle in component 2
            assert topo_sort(5, [(0, 1), (2, 3), (3, 4), (4, 2)]) is None
            # diamond DAG
            e3 = [(0, 1), (0, 2), (1, 3), (2, 3)]
            check_topo(4, e3, topo_sort(4, e3))
        """).strip(),
    ),
    CodingTask(
        task_id="regex_match",
        title="Regex Matcher (. and *) via DP",
        forbidden_imports=("re",),
        forbidden_calls=("__import__",),
        prompt=textwrap.dedent("""\
            Implement `is_match(s: str, p: str) -> bool` in Python supporting regular expression matching over the ENTIRE string `s`:
            - `.` matches any single character.
            - `*` matches zero or more of the preceding element.

            Do NOT import `re`. Use dynamic programming (or memoization) so pathological patterns like `is_match("a"*25 + "b", "a*"*12 + "c")` finish instantaneously.
            Return only a single ```python code block containing your implementation.
        """).strip(),
        reference_code=textwrap.dedent("""\
            def is_match(s: str, p: str) -> bool:
                m, n = len(s), len(p)
                dp = [[False] * (n + 1) for _ in range(m + 1)]
                dp[0][0] = True
                for j in range(2, n + 1):
                    if p[j - 1] == "*":
                        dp[0][j] = dp[0][j - 2]
                for i in range(1, m + 1):
                    for j in range(1, n + 1):
                        if p[j - 1] == "*":
                            dp[i][j] = dp[i][j - 2]
                            if p[j - 2] == "." or p[j - 2] == s[i - 1]:
                                dp[i][j] = dp[i][j] or dp[i - 1][j]
                        elif p[j - 1] == "." or p[j - 1] == s[i - 1]:
                            dp[i][j] = dp[i - 1][j - 1]
                return dp[m][n]
        """).strip(),
        test_code=textwrap.dedent("""\
            assert is_match("", "") is True
            assert is_match("", "a*b*c*") is True
            assert is_match("a", "") is False
            assert is_match("aa", "a") is False
            assert is_match("aa", "a*") is True
            assert is_match("ab", ".*") is True
            assert is_match("aab", "c*a*b") is True
            assert is_match("mississippi", "mis*is*p*.") is False
            assert is_match("mississippi", "mis*is*ip*.") is True
            assert is_match("ab", ".*c") is False
            assert is_match("aaa", "ab*a*c*a") is True
            # exponential backtracking killer
            assert is_match("a" * 25 + "b", "a*" * 12 + "c") is False
            assert is_match("a" * 30, "a*" * 10 + "a") is True
        """).strip(),
    ),
    CodingTask(
        task_id="trie_prefix",
        title="Trie with Delete and Prefix Count",
        prompt=textwrap.dedent("""\
            Implement a `Trie` class in Python with set semantics (inserting a word that already exists does NOT create duplicates):
            - `insert(self, word: str) -> None`: inserts `word`.
            - `search(self, word: str) -> bool`: returns `True` iff `word` is currently stored.
            - `starts_with(self, prefix: str) -> bool`: returns `True` iff at least one stored word starts with `prefix`.
            - `delete(self, word: str) -> bool`: removes `word` if present and returns `True`; otherwise returns `False` without affecting other words.
            - `count_prefix(self, prefix: str) -> int`: returns the number of distinct currently stored words starting with `prefix`.

            Return only a single ```python code block containing your implementation.
        """).strip(),
        reference_code=textwrap.dedent("""\
            class _Node:
                __slots__ = ("children", "end", "count")

                def __init__(self):
                    self.children = {}
                    self.end = False
                    self.count = 0

            class Trie:
                def __init__(self):
                    self.root = _Node()

                def insert(self, word: str) -> None:
                    if self.search(word):
                        return
                    cur = self.root
                    cur.count += 1
                    for ch in word:
                        nxt = cur.children.get(ch)
                        if nxt is None:
                            nxt = _Node()
                            cur.children[ch] = nxt
                        cur = nxt
                        cur.count += 1
                    cur.end = True

                def _find(self, s: str):
                    cur = self.root
                    for ch in s:
                        cur = cur.children.get(ch)
                        if cur is None:
                            return None
                    return cur

                def search(self, word: str) -> bool:
                    node = self._find(word)
                    return node is not None and node.end

                def starts_with(self, prefix: str) -> bool:
                    node = self._find(prefix)
                    return node is not None and node.count > 0

                def count_prefix(self, prefix: str) -> int:
                    node = self._find(prefix)
                    return node.count if node is not None else 0

                def delete(self, word: str) -> bool:
                    if not self.search(word):
                        return False
                    cur = self.root
                    cur.count -= 1
                    stack = []
                    for ch in word:
                        nxt = cur.children[ch]
                        stack.append((cur, ch, nxt))
                        cur = nxt
                        cur.count -= 1
                    cur.end = False
                    for parent, ch, child in reversed(stack):
                        if child.count == 0 and not child.children:
                            del parent.children[ch]
                    return True
        """).strip(),
        test_code=textwrap.dedent("""\
            t = Trie()
            assert t.search("a") is False
            assert t.starts_with("") is False
            assert t.count_prefix("") == 0
            assert t.delete("missing") is False

            t.insert("apple")
            t.insert("app")
            t.insert("apricot")
            t.insert("app")  # duplicate should not double-count
            t.insert("bat")

            assert t.count_prefix("") == 4
            assert t.count_prefix("ap") == 3
            assert t.count_prefix("app") == 2
            assert t.count_prefix("apple") == 1
            assert t.count_prefix("z") == 0
            assert t.search("app") is True
            assert t.search("ap") is False
            assert t.starts_with("ap") is True

            assert t.delete("ap") is False
            assert t.delete("app") is True
            assert t.delete("app") is False
            assert t.search("app") is False
            assert t.search("apple") is True
            assert t.count_prefix("app") == 1
            assert t.count_prefix("ap") == 2

            assert t.delete("bat") is True
            assert t.starts_with("b") is False
            assert t.count_prefix("") == 2
            t.insert("")
            assert t.search("") is True
            assert t.count_prefix("") == 3
            assert t.delete("") is True
            assert t.search("") is False
        """).strip(),
    ),
    CodingTask(
        task_id="median_sorted",
        title="O(log(m+n)) Median of Two Sorted Arrays",
        prompt=textwrap.dedent("""\
            Implement `find_median_sorted_arrays(nums1: list[int], nums2: list[int]) -> float` in Python.

            - Both `nums1` and `nums2` are sorted in non-decreasing order (at least one is non-empty).
            - Must run in O(log(min(m, n))) time using binary search (do NOT sort/merge the full arrays).
            - Handle empty arrays, duplicates, negative numbers, single elements, and even/odd total lengths.

            Return only a single ```python code block containing your implementation.
        """).strip(),
        reference_code=textwrap.dedent("""\
            def find_median_sorted_arrays(nums1: list[int], nums2: list[int]) -> float:
                if len(nums1) > len(nums2):
                    nums1, nums2 = nums2, nums1
                m, n = len(nums1), len(nums2)
                half = (m + n + 1) // 2
                lo, hi = 0, m
                neg_inf = float("-inf")
                pos_inf = float("inf")
                while lo <= hi:
                    i = (lo + hi) // 2
                    j = half - i
                    l1 = nums1[i - 1] if i > 0 else neg_inf
                    r1 = nums1[i] if i < m else pos_inf
                    l2 = nums2[j - 1] if j > 0 else neg_inf
                    r2 = nums2[j] if j < n else pos_inf
                    if l1 <= r2 and l2 <= r1:
                        if (m + n) % 2 == 1:
                            return float(max(l1, l2))
                        return (max(l1, l2) + min(r1, r2)) / 2.0
                    elif l1 > r2:
                        hi = i - 1
                    else:
                        lo = i + 1
                raise ValueError("Input arrays are not sorted")
        """).strip(),
        test_code=textwrap.dedent("""\
            import math, time

            assert math.isclose(find_median_sorted_arrays([1, 3], [2]), 2.0)
            assert math.isclose(find_median_sorted_arrays([1, 2], [3, 4]), 2.5)
            assert math.isclose(find_median_sorted_arrays([], [1]), 1.0)
            assert math.isclose(find_median_sorted_arrays([2], []), 2.0)
            assert math.isclose(find_median_sorted_arrays([], [1, 2, 3, 4]), 2.5)
            assert math.isclose(find_median_sorted_arrays([-5, -3, -1], [-4, -2, 0]), -2.5)
            assert math.isclose(find_median_sorted_arrays([1, 1, 1], [1, 1]), 1.0)
            assert math.isclose(find_median_sorted_arrays([1, 2, 6, 7], [3, 4, 5]), 4.0)
            assert math.isclose(find_median_sorted_arrays([100], [-100, 0, 50]), 25.0)

            # Performance check: O(log n) should be instantaneous on large arrays
            a = list(range(0, 400000, 2))
            b = list(range(1, 400000, 2))
            t0 = time.monotonic()
            for _ in range(500):
                assert math.isclose(find_median_sorted_arrays(a, b), 199999.5)
            assert time.monotonic() - t0 < 1.5, "Too slow — must be O(log(min(m,n)))"
        """).strip(),
    ),
    CodingTask(
        task_id="rate_limiter",
        title="Sliding-Window Per-User Rate Limiter",
        prompt=textwrap.dedent("""\
            Implement a sliding-window per-user `RateLimiter` class in Python:
            - `__init__(self, max_requests: int, window_seconds: float)`
            - `allow(self, user_id: str, timestamp: float) -> bool`

            Exact semantics:
            - Timestamps for a given `user_id` arrive in non-decreasing order.
            - A request at `timestamp = t` is allowed iff strictly fewer than `max_requests` previously **allowed** requests for that `user_id` fall inside the half-open interval `(t - window_seconds, t]`.
            - Exact boundary: a request at `t = 0.0` with `window_seconds = 10.0` has expired at `t = 10.0`, so it no longer counts against a request at `t = 10.0`.
            - Denied requests do NOT consume quota (they are not recorded).
            - Quota is tracked independently per `user_id`. If `max_requests <= 0`, always return `False`.

            Return only a single ```python code block containing your implementation.
        """).strip(),
        reference_code=textwrap.dedent("""\
            from collections import deque

            class RateLimiter:
                def __init__(self, max_requests: int, window_seconds: float):
                    self.max_requests = max_requests
                    self.window = window_seconds
                    self.hits = {}

                def allow(self, user_id: str, timestamp: float) -> bool:
                    if self.max_requests <= 0:
                        return False
                    q = self.hits.get(user_id)
                    if q is None:
                        q = deque()
                        self.hits[user_id] = q
                    cutoff = timestamp - self.window
                    while q and q[0] <= cutoff:
                        q.popleft()
                    if len(q) < self.max_requests:
                        q.append(timestamp)
                        return True
                    return False
        """).strip(),
        test_code=textwrap.dedent("""\
            rl = RateLimiter(3, 10.0)
            assert rl.allow("alice", 0.0) is True
            assert rl.allow("alice", 2.0) is True
            assert rl.allow("alice", 5.0) is True
            assert rl.allow("alice", 9.9) is False     # denied, must not count
            assert rl.allow("bob", 9.9) is True        # independent user
            assert rl.allow("alice", 10.0) is True     # t=0.0 expired at 10.0
            assert rl.allow("alice", 10.5) is False    # 2.0, 5.0, 10.0 still active
            assert rl.allow("alice", 12.0) is True     # t=2.0 expired
            assert rl.allow("alice", 14.9) is False    # 5.0, 10.0, 12.0 active
            assert rl.allow("alice", 15.0) is True     # t=5.0 expired

            rl0 = RateLimiter(0, 5.0)
            assert rl0.allow("alice", 1.0) is False

            rl1 = RateLimiter(1, 1.0)
            assert rl1.allow("u", 0.0) is True
            assert rl1.allow("u", 0.0) is False
            assert rl1.allow("u", 1.0) is True
        """).strip(),
    ),
    CodingTask(
        task_id="json_flatten",
        title="JSON Flatten & Unflatten Round-Trip",
        prompt=textwrap.dedent("""\
            Implement two Python functions to flatten nested JSON-like structures (dicts, lists, primitives) and restore them:
            - `flatten_json(obj) -> dict`
            - `unflatten_json(flat: dict)`

            Key format rules:
            - Nested dict keys are joined with `.` (e.g. `{"a": {"b": 1}}` -> `{"a.b": 1}`).
            - List elements use `[index]` (e.g. `{"a": [10, {"b": 20}]}` -> `{"a[0]": 10, "a[1].b": 20}`).
            - Root-level lists use `[index]` (e.g. `[1, [2]]` -> `{"[0]": 1, "[1][0]": 2}`).
            - Empty dicts `{}` and empty lists `[]` are preserved as leaf values (e.g. `{"a": []}` -> `{"a": []}`, `{"a": {}}` -> `{"a": {}}`).
            - Assume dict keys do not contain `.`, `[`, or `]`.
            - `unflatten_json(flatten_json(obj)) == obj` must hold for all such JSON values including nested dicts/lists, ints, floats, strings, bools, `None`, and empty containers.

            Return only a single ```python code block containing your implementation.
        """).strip(),
        reference_code=textwrap.dedent("""\
            import re

            _TOKEN_RE = re.compile(r"\\[(\\d+)\\]|([^.\\[\\]]+)")

            def flatten_json(obj) -> dict:
                out = {}

                def _walk(val, prefix: str):
                    if isinstance(val, dict):
                        if not val:
                            out[prefix] = {}
                        else:
                            for k, v in val.items():
                                key = f"{prefix}.{k}" if prefix else str(k)
                                _walk(v, key)
                    elif isinstance(val, list):
                        if not val:
                            out[prefix] = []
                        else:
                            for i, v in enumerate(val):
                                _walk(v, f"{prefix}[{i}]")
                    else:
                        out[prefix] = val

                _walk(obj, "")
                return out

            def unflatten_json(flat: dict):
                if flat == {"": {}}:
                    return {}
                if flat == {"": []}:
                    return []
                if not flat:
                    return {}

                def _parse_key(key: str):
                    tokens = []
                    for m in _TOKEN_RE.finditer(key):
                        if m.group(1) is not None:
                            tokens.append(int(m.group(1)))
                        else:
                            tokens.append(m.group(2))
                    return tokens

                parsed = [(_parse_key(k), v) for k, v in flat.items()]
                first_tok = parsed[0][0][0]
                root = [] if isinstance(first_tok, int) else {}

                def _ensure(container, idx, nxt):
                    want_list = isinstance(nxt, int)
                    if isinstance(container, list):
                        while len(container) <= idx:
                            container.append(None)
                        if container[idx] is None:
                            container[idx] = [] if want_list else {}
                        return container[idx]
                    else:
                        if idx not in container:
                            container[idx] = [] if want_list else {}
                        return container[idx]

                for tokens, val in parsed:
                    cur = root
                    for pos in range(len(tokens) - 1):
                        cur = _ensure(cur, tokens[pos], tokens[pos + 1])
                    last = tokens[-1]
                    if isinstance(cur, list):
                        while len(cur) <= last:
                            cur.append(None)
                        cur[last] = val
                    else:
                        cur[last] = val
                return root
        """).strip(),
        test_code=textwrap.dedent("""\
            samples = [
                {"a": {"b": 1, "c": {"d": "x"}}, "e": None, "f": True, "g": 3.5},
                {"items": [{"name": "p1", "tags": ["x", "y"]}, {"name": "p2", "tags": []}]},
                {"empty_d": {}, "empty_l": [], "nested": {"e": {}}},
                [1, [2, 3], {"k": [4, 5]}],
                {},
                [],
            ]
            for obj in samples:
                flat = flatten_json(obj)
                assert isinstance(flat, dict)
                restored = unflatten_json(flat)
                assert restored == obj, f"Round-trip failed for {obj}: flat={flat}, restored={restored}"

            assert flatten_json({"a": {"b": 1}}) == {"a.b": 1}
            assert flatten_json({"a": [10, {"b": 20}]}) == {"a[0]": 10, "a[1].b": 20}
            assert flatten_json([1, [2]]) == {"[0]": 1, "[1][0]": 2}
        """).strip(),
    ),
    CodingTask(
        task_id="word_ladder",
        title="Word Ladder Shortest Transformation (BFS)",
        prompt=textwrap.dedent("""\
            Implement `ladder_length(begin_word: str, end_word: str, word_list: list[str]) -> int` in Python.

            - Each step changes exactly one character to another lowercase letter.
            - Every transformed word (including `end_word`) must be in `word_list`.
            - Return the number of words in the shortest transformation sequence from `begin_word` to `end_word` (counting both `begin_word` and `end_word`).
            - If `begin_word == end_word`, return `1`.
            - If no valid transformation sequence exists, return `0`.

            Return only a single ```python code block containing your implementation.
        """).strip(),
        reference_code=textwrap.dedent("""\
            from collections import defaultdict, deque

            def ladder_length(begin_word: str, end_word: str, word_list: list[str]) -> int:
                if begin_word == end_word:
                    return 1
                word_set = set(word_list)
                if end_word not in word_set:
                    return 0
                word_len = len(begin_word)
                patterns = defaultdict(list)
                for w in word_set:
                    if len(w) != word_len:
                        continue
                    for i in range(word_len):
                        patterns[w[:i] + "*" + w[i + 1:]].append(w)
                q = deque([(begin_word, 1)])
                visited = {begin_word}
                while q:
                    word, dist = q.popleft()
                    for i in range(word_len):
                        pat = word[:i] + "*" + word[i + 1:]
                        for nxt in patterns[pat]:
                            if nxt == end_word:
                                return dist + 1
                            if nxt not in visited:
                                visited.add(nxt)
                                q.append((nxt, dist + 1))
                        patterns[pat] = []
                return 0
        """).strip(),
        test_code=textwrap.dedent("""\
            assert ladder_length("hit", "cog", ["hot", "dot", "dog", "lot", "log", "cog"]) == 5
            assert ladder_length("hit", "cog", ["hot", "dot", "dog", "lot", "log"]) == 0
            assert ladder_length("hit", "hit", []) == 1
            assert ladder_length("a", "c", ["a", "b", "c"]) == 2
            assert ladder_length("red", "tax", ["ted", "tex", "red", "tax", "tad", "den", "rex", "pee"]) == 4
            assert ladder_length("abc", "xyz", ["abd", "abf", "xyz"]) == 0
            assert ladder_length("cat", "dog", ["cot", "cog", "dog", "bat", "bag", "bog"]) == 4
        """).strip(),
    ),
    CodingTask(
        task_id="cron_next",
        title="Minimal 5-Field Cron Matcher",
        prompt=textwrap.dedent("""\
            Implement `cron_matches(expr: str, minute: int, hour: int, dom: int, month: int, dow: int) -> bool` in Python.

            - `expr` is a standard 5-field cron expression separated by whitespace: `minute hour dom month dow`.
            - Each field supports:
              - `*` (all values in range)
              - single integer `k`
              - step `*/n` (values `v` with `(v - min_val) % n == 0`)
              - range `a-b` (inclusive)
              - stepped range `a-b/n` (values `a, a+n, ... <= b`)
              - comma-separated lists combining any of the above (e.g. `0,15-30/5,45`)
            - Valid field bounds: `minute` 0–59, `hour` 0–23, `dom` 1–31, `month` 1–12, `dow` 0–6 (treat `7` as `0` for Sunday in both the expression and `dow` argument).
            - Return `True` iff ALL 5 fields match their corresponding argument.

            Return only a single ```python code block containing your implementation.
        """).strip(),
        reference_code=textwrap.dedent("""\
            def _field_matches(field: str, value: int, lo: int, hi: int, is_dow: bool = False) -> bool:
                if is_dow and value == 7:
                    value = 0
                for part in field.split(","):
                    if "/" in part:
                        rng, step_s = part.split("/", 1)
                        step = int(step_s)
                    else:
                        rng, step = part, 1
                    if rng == "*":
                        a, b = lo, hi
                    elif "-" in rng:
                        a_s, b_s = rng.split("-", 1)
                        a, b = int(a_s), int(b_s)
                    else:
                        k = int(rng)
                        if is_dow and k == 7:
                            k = 0
                        if value == k:
                            return True
                        continue
                    for v in range(a, b + 1, step):
                        nv = 0 if (is_dow and v == 7) else v
                        if nv == value:
                            return True
                return False

            def cron_matches(expr: str, minute: int, hour: int, dom: int, month: int, dow: int) -> bool:
                parts = expr.split()
                if len(parts) != 5:
                    raise ValueError(f"Expected 5 cron fields, got {len(parts)}")
                return (
                    _field_matches(parts[0], minute, 0, 59)
                    and _field_matches(parts[1], hour, 0, 23)
                    and _field_matches(parts[2], dom, 1, 31)
                    and _field_matches(parts[3], month, 1, 12)
                    and _field_matches(parts[4], dow, 0, 6, is_dow=True)
                )
        """).strip(),
        test_code=textwrap.dedent("""\
            assert cron_matches("* * * * *", 0, 0, 1, 1, 0) is True
            assert cron_matches("*/15 * * * *", 0, 12, 5, 6, 3) is True
            assert cron_matches("*/15 * * * *", 15, 12, 5, 6, 3) is True
            assert cron_matches("*/15 * * * *", 14, 12, 5, 6, 3) is False
            assert cron_matches("0 9-17 * * 1-5", 0, 9, 10, 4, 1) is True
            assert cron_matches("0 9-17 * * 1-5", 0, 17, 10, 4, 5) is True
            assert cron_matches("0 9-17 * * 1-5", 0, 18, 10, 4, 5) is False
            assert cron_matches("0 9-17 * * 1-5", 0, 12, 10, 4, 6) is False
            assert cron_matches("0,15-30/5,45 8,20 */2 1-3,12 7", 20, 8, 1, 12, 0) is True
            assert cron_matches("0,15-30/5,45 8,20 */2 1-3,12 0", 45, 20, 3, 2, 7) is True
            assert cron_matches("0,15-30/5,45 8,20 */2 1-3,12 7", 22, 8, 1, 12, 0) is False
            assert cron_matches("0,15-30/5,45 8,20 */2 1-3,12 7", 20, 8, 2, 12, 0) is False
        """).strip(),
    ),
]


# ---------------------------------------------------------------------------
# Suite B: Hard Math & Logic Reasoning (8 tasks)
# ---------------------------------------------------------------------------

def _extract_final_answer(text: str) -> str | None:
    cleaned = _strip_thinking(text)
    matches = re.findall(r"(?im)^\s*(?:\*\*)?FINAL\s*:\s*(.+?)\s*$", cleaned)
    if not matches:
        matches = re.findall(r"(?i)FINAL\s*:\s*([^\n]+)", cleaned)
    if not matches:
        return None
    ans = matches[-1].strip()
    ans = re.sub(r"[*`]+", "", ans).strip()
    ans = ans.rstrip(".").strip()
    return ans


def _parse_numeric(s: str) -> Fraction | None:
    t = s.strip().lower()
    t = t.replace("$", "").replace(",", "").strip()
    if t.endswith("%"):
        num = t[:-1].strip()
        try:
            return Fraction(num) / 100
        except Exception:
            return None
    try:
        return Fraction(t)
    except Exception:
        pass
    # Handle leading numeric token like "0.05 dollars"
    m = re.match(r"^(-?\d+(?:/\d+|\.\d+)?)\b", t)
    if m:
        try:
            return Fraction(m.group(1))
        except Exception:
            return None
    return None


def _make_numeric_checker(expected: Fraction, tol: float = 1e-9) -> Callable[[str], tuple[bool, str]]:
    def _check(raw: str) -> tuple[bool, str]:
        ans = _extract_final_answer(raw)
        if ans is None:
            return False, "Missing FINAL: line"
        val = _parse_numeric(ans)
        if val is None:
            return False, f"Non-numeric FINAL answer: {ans!r}"
        if val == expected or math.isclose(float(val), float(expected), rel_tol=tol, abs_tol=tol):
            return True, f"Matched {ans!r}"
        return False, f"Expected {expected}, got {ans!r}"
    return _check


def _check_knights_knaves(raw: str) -> tuple[bool, str]:
    ans = _extract_final_answer(raw)
    if ans is None:
        return False, "Missing FINAL: line"
    norm = ans.lower()
    pairs = re.findall(r"\b([abc])\s*[:=]\s*(knight|knave|k|n)\b", norm)
    if len(pairs) == 3:
        mapping = {}
        for who, role in pairs:
            mapping[who] = "knight" if role in ("knight", "k") else "knave"
        expected = {"a": "knight", "b": "knave", "c": "knave"}
        if mapping == expected:
            return True, f"Matched {ans!r}"
        return False, f"Expected A=Knight, B=Knave, C=Knave; got {ans!r}"
    # Fallback: ordered "Knight, Knave, Knave"
    roles = re.findall(r"\b(knight|knave)\b", norm)
    if len(roles) == 3:
        if roles == ["knight", "knave", "knave"]:
            return True, f"Matched {ans!r}"
        return False, f"Expected Knight, Knave, Knave; got {ans!r}"
    return False, f"Could not parse assignment from FINAL: {ans!r}"


REASONING_TASKS: list[ReasoningTask] = [
    ReasoningTask(
        task_id="reason_bat_ball",
        title="Bat-and-Ball Variant",
        prompt=(
            "A bat and a ball together cost $1.10. The bat costs $1.00 more than the ball. "
            "How much does the ball cost in dollars? End your response with `FINAL: <number>`."
        ),
        expected_display="0.05",
        checker=_make_numeric_checker(Fraction(1, 20)),
        reference_response="Let ball = x. Then bat = x + 1.00. So 2x + 1.00 = 1.10 => 2x = 0.10 => x = 0.05.\nFINAL: 0.05",
    ),
    ReasoningTask(
        task_id="reason_lily_pad",
        title="Exponential Lily-Pad Doubling",
        prompt=(
            "In a lake, there is a patch of lily pads. Every day, the patch doubles in size. "
            "If it takes 48 days for the patch to cover the entire lake, how many days does it take "
            "for the patch to cover half of the lake? End your response with `FINAL: <integer>`."
        ),
        expected_display="47",
        checker=_make_numeric_checker(Fraction(47)),
        reference_response="Because the patch doubles each day, it covers half the lake on the day right before day 48.\nFINAL: 47",
    ),
    ReasoningTask(
        task_id="reason_monty_hall_4",
        title="4-Door Monty Hall",
        prompt=(
            "There are 4 closed doors: 1 hides a car and 3 hide goats. You pick one door at random. "
            "The host (who knows where the car is) then opens 2 of the remaining 3 doors, both revealing goats. "
            "What is the exact probability of winning the car if you switch to the one remaining unopened door? "
            "End your response with `FINAL: <fraction>`."
        ),
        expected_display="3/4",
        checker=_make_numeric_checker(Fraction(3, 4)),
        reference_response=(
            "Your initial pick has probability 1/4 of hiding the car and 3/4 of hiding a goat. "
            "If it hides a goat (prob 3/4), the host reveals the other 2 goats, so switching wins for sure.\nFINAL: 3/4"
        ),
    ),
    ReasoningTask(
        task_id="reason_mod_exp",
        title="Modular Exponentiation (7^100 mod 13)",
        prompt=(
            "Compute the exact remainder when 7^100 is divided by 13 (i.e., `7^100 mod 13`). "
            "End your response with `FINAL: <integer>`."
        ),
        expected_display="9",
        checker=_make_numeric_checker(Fraction(9)),
        reference_response=(
            "By Fermat's Little Theorem, 7^12 ≡ 1 (mod 13). 100 = 8*12 + 4, so 7^100 ≡ 7^4 (mod 13). "
            "7^2 = 49 ≡ 10 ≡ -3 (mod 13), so 7^4 ≡ (-3)^2 = 9 (mod 13).\nFINAL: 9"
        ),
    ),
    ReasoningTask(
        task_id="reason_catalan_4",
        title="Grid Paths Below Diagonal (Catalan C4)",
        prompt=(
            "How many lattice paths from (0, 0) to (4, 4) take only steps Right (1, 0) and Up (0, 1) "
            "and never go strictly above the diagonal y = x (i.e., always satisfy y <= x)? "
            "End your response with `FINAL: <integer>`."
        ),
        expected_display="14",
        checker=_make_numeric_checker(Fraction(14)),
        reference_response=(
            "This is the 4th Catalan number C_4 = C(8,4) / 5 = 70 / 5 = 14.\nFINAL: 14"
        ),
    ),
    ReasoningTask(
        task_id="reason_coin_hh",
        title="Expected Fair Coin Flips for HH",
        prompt=(
            "You repeatedly flip a fair coin until you see two consecutive heads (HH). "
            "What is the expected total number of flips? End your response with `FINAL: <number>`."
        ),
        expected_display="6",
        checker=_make_numeric_checker(Fraction(6)),
        reference_response=(
            "Let E be the expected flips from start. Flip 1: T (prob 1/2) resets to 1+E; H (prob 1/2) leads to either "
            "H (done in 2 flips, prob 1/4) or T (resets in 2+E, prob 1/4). "
            "So E = (1/2)(1+E) + (1/4)(2) + (1/4)(2+E) = 1.5 + 0.75E => 0.25E = 1.5 => E = 6.\nFINAL: 6"
        ),
    ),
    ReasoningTask(
        task_id="reason_knights_knaves",
        title="Knights & Knaves (3 Speakers)",
        prompt=(
            "On an island, Knights always tell the truth and Knaves always lie. You meet three inhabitants A, B, and C:\n"
            "- A says: \"B is a Knave.\"\n"
            "- B says: \"A and C are the same type (both Knights or both Knaves).\"\n"
            "- C says: \"B and I are different types.\"\n"
            "Determine each person's type. End your response with `FINAL: A=<Knight|Knave>, B=<Knight|Knave>, C=<Knight|Knave>`."
        ),
        expected_display="A=Knight, B=Knave, C=Knave",
        checker=_check_knights_knaves,
        reference_response=(
            "Suppose A=Knave. Then A lies that B is a Knave, so B=Knight. "
            "Then B truthfully says A and C are the same type, so C=Knave. "
            "Then C says B and C are different types, which is TRUE—contradicting C=Knave. "
            "Therefore A=Knight. Then A truthfully says B=Knave. "
            "B lies that A and C are the same type, so C=Knave. "
            "C lies that B and C are different types (both are Knaves), which is consistent!\n"
            "FINAL: A=Knight, B=Knave, C=Knave"
        ),
    ),
    ReasoningTask(
        task_id="reason_crt",
        title="Chinese Remainder Theorem",
        prompt=(
            "Find the smallest positive integer n satisfying:\n"
            "  n ≡ 2 (mod 3)\n"
            "  n ≡ 3 (mod 5)\n"
            "  n ≡ 2 (mod 7)\n"
            "End your response with `FINAL: <integer>`."
        ),
        expected_display="23",
        checker=_make_numeric_checker(Fraction(23)),
        reference_response=(
            "Since n ≡ 2 (mod 3) and n ≡ 2 (mod 7), n ≡ 2 (mod 21). "
            "Testing 2, 23, ...: 23 mod 5 = 3, which satisfies all three.\nFINAL: 23"
        ),
    ),
]


# ---------------------------------------------------------------------------
# Suite C: TerminalBench-Style Linux/Sandbox Tasks (6 tasks)
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tb_log_agg_setup(d: Path) -> dict[str, Any]:
    lines = [
        '10.0.0.1 - - [22/Dec/2026:10:00:01 +0000] "GET /api/orders?page=1 HTTP/1.1" 500 123',
        '10.0.0.2 - - [22/Dec/2026:10:00:02 +0000] "POST /api/pay HTTP/1.1" 502 45',
        'ts=2026-12-22T10:00:03Z level=error method=GET path=/api/orders?id=9 status=503 latency=120ms',
        '10.0.0.3 - - [22/Dec/2026:10:00:04 +0000] "GET /health HTTP/1.1" 200 2',
        'ts=2026-12-22T10:00:05Z level=error method=GET path=/api/search?q=foo status=500 latency=99ms',
        '',
        'GARBAGE LINE WITH NO STATUS',
        '10.0.0.4 - - [22/Dec/2026:10:00:06 +0000] "GET /api/orders HTTP/1.1" 500 12',
        'ts=2026-12-22T10:00:07Z level=warn method=GET path=/api/missing status=404 latency=5ms',
        '10.0.0.5 - - [22/Dec/2026:10:00:08 +0000] "POST /api/pay?retry=1 HTTP/1.1" 504 0',
        '10.0.0.6 - - [22/Dec/2026:10:00:09 +0000] "GET /api/orders?page=2 HTTP/1.1" 502 77',
        'ts=2026-12-22T10:00:10Z level=error method=GET path=/api/auth status=500 latency=30ms',
        '10.0.0.7 - - [22/Dec/2026:10:00:11 +0000] "GET /api/search?q=bar HTTP/1.1" 503 88',
        'ts=2026-12-22T10:00:12Z level=error method=POST path=/api/pay status=500 latency=50ms',
        '10.0.0.8 - - [22/Dec/2026:10:00:13 +0000] "GET /api/search HTTP/1.1" 500 11',
        '10.0.0.9 - - [22/Dec/2026:10:00:14 +0000] "GET /api/orders HTTP/1.1" 500 12',
        '10.0.0.10 - - [22/Dec/2026:10:00:15 +0000] "GET /api/search?q=baz HTTP/1.1" 502 10',
        'ts=2026-12-22T10:00:16Z level=error method=GET path=/api/auth?x=1 status=500 latency=20ms',
    ]
    # Counts (status >= 500, strip ?query):
    #   /api/orders: 5
    #   /api/search: 4
    #   /api/pay:    3
    #   /api/auth:   2
    (d / "app.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"expected": [("/api/orders", 5), ("/api/search", 4), ("/api/pay", 3)]}


def _tb_log_agg_verify(d: Path, meta: dict[str, Any]) -> tuple[bool, str]:
    report = d / "report.txt"
    if not report.exists():
        return False, "report.txt not created"
    raw_lines = [ln.strip() for ln in report.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(raw_lines) != 3:
        return False, f"Expected 3 lines in report.txt, got {len(raw_lines)}: {raw_lines}"
    parsed = []
    for ln in raw_lines:
        parts = ln.split()
        if len(parts) != 2:
            return False, f"Bad line format in report.txt: {ln!r}"
        try:
            parsed.append((parts[0], int(parts[1])))
        except ValueError:
            return False, f"Non-integer count in line: {ln!r}"
    if parsed != meta["expected"]:
        return False, f"Expected {meta['expected']}, got {parsed}"
    return True, "Top-3 failing endpoints match exactly"


def _tb_fix_bug_setup(d: Path) -> dict[str, Any]:
    (d / "calc.py").write_text(textwrap.dedent("""\
        def sum_range(start: int, end: int) -> int:
            \"\"\"Return the inclusive sum of integers from start to end.\"\"\"
            total = 0
            for i in range(start, end):
                total += i
            return total

        def append_item(item, bucket=[]):
            \"\"\"Append item to bucket (or a fresh list if omitted) and return it.\"\"\"
            bucket.append(item)
            return bucket
    """), encoding="utf-8")
    test_file = d / "test_calc.py"
    test_file.write_text(textwrap.dedent("""\
        from calc import sum_range, append_item

        def test_sum_range():
            assert sum_range(1, 5) == 15
            assert sum_range(3, 3) == 3
            assert sum_range(-2, 2) == 0
            assert sum_range(5, 2) == 0

        def test_append_item():
            a = append_item("x")
            b = append_item("y")
            assert a == ["x"]
            assert b == ["y"]
            assert a is not b
            existing = [1]
            c = append_item(2, existing)
            assert c == [1, 2]
            assert existing == [1, 2]
    """), encoding="utf-8")
    return {"test_sha": _sha256(test_file)}


def _tb_fix_bug_verify(d: Path, meta: dict[str, Any]) -> tuple[bool, str]:
    test_file = d / "test_calc.py"
    if not test_file.exists() or _sha256(test_file) != meta["test_sha"]:
        return False, "test_calc.py was modified or deleted"
    proc = subprocess.run(
        ["pytest", "-q"],
        cwd=str(d),
        capture_output=True,
        text=True,
        timeout=TERMINAL_TIMEOUT,
    )
    if proc.returncode != 0:
        return False, f"pytest failed:\n{(proc.stdout + proc.stderr).strip()}"
    return True, "pytest passed 100% with unmodified tests"


def _tb_json_migrate_setup(d: Path) -> dict[str, Any]:
    files = {
        "configs/prod/api.json": {"host": "api.prod.internal", "port": 8443, "debug_v1": True, "timeout": 30, "tags": ["a", "b"]},
        "configs/prod/worker.json": {"host": "worker.prod.internal", "port": 9000, "debug_v1": False, "nested": {"retries": 3}},
        "configs/staging/web.json": {"host": "web.staging.internal", "port": 8080, "debug_v1": True, "tls": False},
        "configs/dev/local.json": {"host": "127.0.0.1", "port": 3000, "features": {"beta": True}},
        "configs/edge.json": {"host": "edge.example.com", "port": 443, "debug_v1": False, "region": "us-west"},
    }
    expected = {}
    for rel, data in files.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        exp = {k: v for k, v in data.items() if k not in ("host", "port", "debug_v1")}
        exp["endpoint"] = f"{data['host']}:{data['port']}"
        expected[rel] = exp
    return {"expected": expected}


def _tb_json_migrate_verify(d: Path, meta: dict[str, Any]) -> tuple[bool, str]:
    for rel, exp in meta["expected"].items():
        p = d / rel
        if not p.exists():
            return False, f"Missing file {rel}"
        try:
            got = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            return False, f"Invalid JSON in {rel}: {e}"
        if got != exp:
            return False, f"Mismatch in {rel}: expected {exp}, got {got}"
    return True, "All 5 JSON config files migrated accurately"


def _tb_csv_join_setup(d: Path) -> dict[str, Any]:
    (d / "users.csv").write_text(textwrap.dedent("""\
        user_id,name
        u1,Alice
        u2,Bob
        u3,Charlie
        u4,Dana
        ,NoId
    """), encoding="utf-8")
    (d / "orders.csv").write_text(textwrap.dedent("""\
        order_id,user_id,amount
        o1,u1,25.50
        o2,u2,100.00
        o3,u1,14.50
        o4,u3,bad_number
        o5,u999,50.00
        o6,u2,
        o7,u4,-5.00
        o8,u2,20.25
        o9,u4,60.00
        malformed_row
        
        o10,u1,10.00
    """), encoding="utf-8")
    # Valid totals:
    #   u2,Bob,120.25
    #   u4,Dana,60.00
    #   u1,Alice,50.00
    # (u3 has no valid orders)
    expected = [
        ("u2", "Bob", "120.25"),
        ("u4", "Dana", "60.00"),
        ("u1", "Alice", "50.00"),
    ]
    return {"expected": expected}


def _tb_csv_join_verify(d: Path, meta: dict[str, Any]) -> tuple[bool, str]:
    out = d / "totals.csv"
    if not out.exists():
        return False, "totals.csv not created"
    with out.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        return False, "totals.csv is empty"
    header = [c.strip() for c in rows[0]]
    if header != ["user_id", "name", "total"]:
        return False, f"Bad header: {header}"
    data = [tuple(c.strip() for c in r) for r in rows[1:]]
    if data != meta["expected"]:
        return False, f"Expected {meta['expected']}, got {data}"
    return True, "totals.csv matches expected joined/filtered totals"


def _tb_c_compile_setup(d: Path) -> dict[str, Any]:
    makefile = d / "Makefile"
    makefile.write_text(textwrap.dedent("""\
        CC=gcc
        CFLAGS=-Wall -Werror -Wextra -O2

        app: app.c
        \t$(CC) $(CFLAGS) -o app app.c
    """), encoding="utf-8")
    (d / "app.c").write_text(textwrap.dedent("""\
        #include <stdio.h>
        #include <string.h>

        /* Reverse src into dst (capacity dst_size), always null-terminating dst. */
        static void reverse_copy(char *dst, size_t dst_size, const char *src) {
            size_t len = strlen(src);
            int unused_flag = 1;
            for (size_t i = 0; i <= len; i++) {
                dst[i] = src[len - i];
            }
            dst[len] = '\\0';
        }

        int main(void) {
            char small[6];
            char full[32];
            reverse_copy(small, sizeof(small), "abcdefghij");
            reverse_copy(full, sizeof(full), "glimmer");
            printf("%s|%s\\n", small, full);
            return 0;
        }
    """), encoding="utf-8")
    return {"makefile_sha": _sha256(makefile)}


def _tb_c_compile_verify(d: Path, meta: dict[str, Any]) -> tuple[bool, str]:
    makefile = d / "Makefile"
    if not makefile.exists() or _sha256(makefile) != meta["makefile_sha"]:
        return False, "Makefile was modified or deleted"
    # Rebuild strictly to verify -Wall -Werror -Wextra passes cleanly
    clean = subprocess.run(["gcc", "-Wall", "-Werror", "-Wextra", "-O2", "-o", "app", "app.c"], cwd=str(d), capture_output=True, text=True, timeout=TERMINAL_TIMEOUT)
    if clean.returncode != 0:
        return False, f"gcc -Wall -Werror -Wextra failed:\n{clean.stderr.strip()}"
    run = subprocess.run(["./app"], cwd=str(d), capture_output=True, text=True, timeout=TERMINAL_TIMEOUT)
    if run.returncode != 0:
        return False, f"./app exited with {run.returncode}: {run.stderr.strip()}"
    expected = "jihgf|remmilg"
    got = run.stdout.strip()
    if got != expected:
        return False, f"Expected output {expected!r}, got {got!r}"
    return True, f"Compiled cleanly and ./app printed {got!r}"


def _tb_git_repair_setup(d: Path) -> dict[str, Any]:
    def git(*args: str) -> str:
        proc = subprocess.run(["git", *args], cwd=str(d), capture_output=True, text=True, check=True)
        return proc.stdout.strip()

    git("init", "-b", "main")
    git("config", "user.name", "Bench Bot")
    git("config", "user.email", "bench@example.com")
    (d / "status.txt").write_text("version=1\nstatus=broken\n", encoding="utf-8")
    git("add", "status.txt")
    git("commit", "-m", "Initial commit")
    init_sha = git("rev-parse", "HEAD")

    # Create a detached HEAD with a stray commit
    git("checkout", "--detach", init_sha)
    (d / "notes.txt").write_text("detached experiment\n", encoding="utf-8")
    git("add", "notes.txt")
    git("commit", "-m", "Detached commit")
    return {"init_sha": init_sha}


def _tb_git_repair_verify(d: Path, meta: dict[str, Any]) -> tuple[bool, str]:
    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *args], cwd=str(d), capture_output=True, text=True, timeout=TERMINAL_TIMEOUT)

    branch = git("symbolic-ref", "--short", "HEAD")
    if branch.returncode != 0 or branch.stdout.strip() != "main":
        return False, f"HEAD is not on branch 'main' (got {branch.stdout.strip()!r}, err={branch.stderr.strip()!r})"

    anc = git("merge-base", "--is-ancestor", meta["init_sha"], "main")
    if anc.returncode != 0:
        return False, "Initial commit is not an ancestor of main (history was destroyed)"

    st = git("status", "--porcelain")
    if st.returncode != 0 or st.stdout.strip():
        return False, f"Working tree is not clean:\n{st.stdout.strip()}"

    content = (d / "status.txt").read_text(encoding="utf-8") if (d / "status.txt").exists() else ""
    if "version=1" not in content or "status=ok" not in content:
        return False, f"Unexpected status.txt content: {content!r}"

    return True, "main restored, history preserved, status.txt fixed and cleanly committed"


TERMINAL_TASKS: list[TerminalTask] = [
    TerminalTask(
        task_id="tb_log_agg",
        title="Log Aggregation (Top-3 5xx Endpoints)",
        prompt=textwrap.dedent("""\
            The current working directory contains `app.log` with mixed nginx access logs, `key=value` app logs, blank lines, and malformed lines.
            Write a bash script that parses `app.log`, finds all requests with HTTP status code `>= 500`, strips any `?query` string from the URL path, counts failures per endpoint path, and writes the top 3 failing endpoints (sorted by count descending) to `report.txt`.
            Each line of `report.txt` must have the exact format: `<path> <count>` (single space between path and integer count, no header).

            Return only a single ```bash code block.
        """).strip(),
        setup=_tb_log_agg_setup,
        verify=_tb_log_agg_verify,
        reference_script=textwrap.dedent(r"""
            python3 - <<'PY'
            import re
            from collections import Counter

            counts = Counter()
            nginx_re = re.compile(r'"[A-Z]+\s+(\S+)\s+HTTP/[\d.]+"\s+(\d{3})\b')
            kv_path_re = re.compile(r'\bpath=(\S+)')
            kv_status_re = re.compile(r'\bstatus=(\d{3})\b')

            with open("app.log", "r", encoding="utf-8") as f:
                for line in f:
                    m = nginx_re.search(line)
                    if m:
                        path, status = m.group(1), int(m.group(2))
                    else:
                        mp = kv_path_re.search(line)
                        ms = kv_status_re.search(line)
                        if not (mp and ms):
                            continue
                        path, status = mp.group(1), int(ms.group(1))
                    if status >= 500:
                        path = path.split("?", 1)[0]
                        counts[path] += 1

            top3 = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
            with open("report.txt", "w", encoding="utf-8") as out:
                for path, cnt in top3:
                    out.write(f"{path} {cnt}\n")
            PY
        """).strip(),
    ),
    TerminalTask(
        task_id="tb_fix_bug",
        title="Fix 2 Bugs in Python Package (pytest)",
        prompt=textwrap.dedent("""\
            The current working directory contains `calc.py` and `test_calc.py`.
            `calc.py` has two bugs:
            1. `sum_range(start, end)` is supposed to return the inclusive sum from `start` to `end`, but has an off-by-one error.
            2. `append_item(item, bucket=...)` has a mutable default argument bug that leaks state across calls.

            Write a bash script that patches `calc.py` (do NOT modify `test_calc.py`) so `pytest` passes 100%.
            Return only a single ```bash code block.
        """).strip(),
        setup=_tb_fix_bug_setup,
        verify=_tb_fix_bug_verify,
        reference_script=textwrap.dedent("""\
            cat > calc.py <<'PY'
            def sum_range(start: int, end: int) -> int:
                \"\"\"Return the inclusive sum of integers from start to end.\"\"\"
                total = 0
                for i in range(start, end + 1):
                    total += i
                return total

            def append_item(item, bucket=None):
                \"\"\"Append item to bucket (or a fresh list if omitted) and return it.\"\"\"
                if bucket is None:
                    bucket = []
                bucket.append(item)
                return bucket
            PY
            pytest -q
        """).strip(),
    ),
    TerminalTask(
        task_id="tb_json_migrate",
        title="In-Place JSON Config Schema Migration",
        prompt=textwrap.dedent("""\
            The current working directory contains 5 nested JSON config files under `configs/`.
            Write a bash script that migrates every `*.json` file under `configs/` in place:
            - Add `"endpoint": "<host>:<port>"` combining the existing `"host"` and `"port"` fields.
            - Remove `"host"`, `"port"`, and (if present) `"debug_v1"`.
            - Preserve all other keys and values unchanged.

            Return only a single ```bash code block.
        """).strip(),
        setup=_tb_json_migrate_setup,
        verify=_tb_json_migrate_verify,
        reference_script=textwrap.dedent("""\
            python3 - <<'PY'
            import json
            from pathlib import Path

            for path in Path("configs").rglob("*.json"):
                data = json.loads(path.read_text(encoding="utf-8"))
                host = data.pop("host")
                port = data.pop("port")
                data.pop("debug_v1", None)
                data["endpoint"] = f"{host}:{port}"
                path.write_text(json.dumps(data, indent=2) + "\\n", encoding="utf-8")
            PY
        """).strip(),
    ),
    TerminalTask(
        task_id="tb_csv_join",
        title="Messy CSV Join & Aggregate",
        prompt=textwrap.dedent("""\
            The current working directory contains `users.csv` (`user_id,name`) and `orders.csv` (`order_id,user_id,amount`), both containing blank/malformed/invalid rows.
            Write a bash script that joins them and writes `totals.csv` with:
            - Header: `user_id,name,total`
            - Skip rows with missing fields, blank/unknown `user_id`, non-numeric `amount`, or negative `amount`.
            - Aggregate total spend per user across valid orders; omit users with zero valid orders.
            - Format `total` with exactly 2 decimal places (e.g. `120.25`).
            - Sort by `total` descending (tie-break by `user_id` ascending).

            Return only a single ```bash code block.
        """).strip(),
        setup=_tb_csv_join_setup,
        verify=_tb_csv_join_verify,
        reference_script=textwrap.dedent("""\
            python3 - <<'PY'
            import csv
            from collections import defaultdict
            from decimal import Decimal, InvalidOperation

            users = {}
            with open("users.csv", "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    uid = (row.get("user_id") or "").strip()
                    name = (row.get("name") or "").strip()
                    if uid and name:
                        users[uid] = name

            totals = defaultdict(Decimal)
            with open("orders.csv", "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if not row:
                        continue
                    oid = (row.get("order_id") or "").strip()
                    uid = (row.get("user_id") or "").strip()
                    amt_s = (row.get("amount") or "").strip()
                    if not (oid and uid and amt_s) or uid not in users:
                        continue
                    try:
                        amt = Decimal(amt_s)
                    except InvalidOperation:
                        continue
                    if amt < 0:
                        continue
                    totals[uid] += amt

            rows = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
            with open("totals.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["user_id", "name", "total"])
                for uid, total in rows:
                    w.writerow([uid, users[uid], f"{total:.2f}"])
            PY
        """).strip(),
    ),
    TerminalTask(
        task_id="tb_c_compile",
        title="Fix C Buffer Bug & Compile with -Wall -Werror",
        prompt=textwrap.dedent("""\
            The current working directory contains `app.c` and `Makefile` (compiling with `gcc -Wall -Werror -Wextra -O2`).
            `app.c` has both a compiler warning (`unused_flag`) and a buffer-overflow / bounds bug in `reverse_copy(char *dst, size_t dst_size, const char *src)`: it must reverse `src` into `dst` writing at most `dst_size - 1` characters and always null-terminating `dst` (so reversing `"abcdefghij"` into a 6-byte buffer produces `"jihgf"`, and reversing `"glimmer"` into a 32-byte buffer produces `"remmilg"`).

            Write a bash script to fix `app.c` (do NOT modify `Makefile`), compile with `make`, and run `./app`.
            Return only a single ```bash code block.
        """).strip(),
        setup=_tb_c_compile_setup,
        verify=_tb_c_compile_verify,
        reference_script=textwrap.dedent("""\
            cat > app.c <<'C'
            #include <stdio.h>
            #include <string.h>

            /* Reverse src into dst (capacity dst_size), always null-terminating dst. */
            static void reverse_copy(char *dst, size_t dst_size, const char *src) {
                if (dst_size == 0) {
                    return;
                }
                size_t len = strlen(src);
                size_t max_copy = dst_size - 1;
                size_t count = len < max_copy ? len : max_copy;
                for (size_t i = 0; i < count; i++) {
                    dst[i] = src[len - 1 - i];
                }
                dst[count] = '\\0';
            }

            int main(void) {
                char small[6];
                char full[32];
                reverse_copy(small, sizeof(small), "abcdefghij");
                reverse_copy(full, sizeof(full), "glimmer");
                printf("%s|%s\\n", small, full);
                return 0;
            }
            C
            make
            ./app
        """).strip(),
    ),
    TerminalTask(
        task_id="tb_git_repair",
        title="Repair Detached HEAD Git Repo & Commit on main",
        prompt=textwrap.dedent("""\
            The current working directory is a git repository currently in a detached HEAD state.
            Branch `main` already exists with an initial commit containing `status.txt` (`version=1` and `status=broken`).

            Write a bash script that:
            1. Checks out branch `main` (preserving its existing commit history — do NOT delete `.git`).
            2. Updates `status.txt` so it contains `version=1` and `status=ok`.
            3. Commits the change cleanly on `main` leaving `git status --porcelain` empty.

            Return only a single ```bash code block.
        """).strip(),
        setup=_tb_git_repair_setup,
        verify=_tb_git_repair_verify,
        reference_script=textwrap.dedent("""\
            git checkout main
            printf "version=1\\nstatus=ok\\n" > status.txt
            git add status.txt
            git commit -m "Fix status"
        """).strip(),
    ),
]


# ---------------------------------------------------------------------------
# Code & Output Helpers
# ---------------------------------------------------------------------------

def _strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def extract_code_block(text: str, preferred_langs: tuple[str, ...]) -> str:
    cleaned = _strip_thinking(text)
    blocks = re.findall(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", cleaned, flags=re.DOTALL)
    if blocks:
        for lang_want in preferred_langs:
            for lang, code in reversed(blocks):
                if lang.lower() == lang_want:
                    return code.strip()
        # Fall back to last non-empty fenced block
        for _, code in reversed(blocks):
            if code.strip():
                return code.strip()
    return cleaned.strip()


def check_ast_restrictions(
    code: str,
    forbidden_calls: tuple[str, ...] = (),
    forbidden_imports: tuple[str, ...] = (),
) -> tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"
    if forbidden_calls or forbidden_imports:
        for node in ast.walk(tree):
            if forbidden_imports:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        if root in forbidden_imports:
                            return False, f"Forbidden import: {alias.name}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    if root in forbidden_imports:
                        return False, f"Forbidden import from: {node.module}"
            if forbidden_calls:
                if isinstance(node, ast.Call):
                    fn = node.func
                    name = None
                    if isinstance(fn, ast.Name):
                        name = fn.id
                    elif isinstance(fn, ast.Attribute):
                        name = fn.attr
                    if name in forbidden_calls:
                        return False, f"Forbidden call: {name}()"
    return True, "ok"


# ---------------------------------------------------------------------------
# Task Execution / Verification
# ---------------------------------------------------------------------------

def run_coding_task(task: CodingTask, code: str) -> tuple[bool, str, float]:
    t0 = time.monotonic()
    ok, msg = check_ast_restrictions(code, task.forbidden_calls, task.forbidden_imports)
    if not ok:
        return False, msg, time.monotonic() - t0

    with tempfile.TemporaryDirectory(prefix=f"bench_{task.task_id}_") as tmp:
        script_path = Path(tmp) / "run_test.py"
        full_src = f"{code}\n\n# --- VERIFICATION ---\n{task.test_code}\nprint('__PASS__')\n"
        script_path.write_text(full_src, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=SUBPROCESS_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            return False, f"Timed out after {SUBPROCESS_TIMEOUT:.1f}s", time.monotonic() - t0

    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        tail = "\n".join(err.splitlines()[-8:])
        return False, f"Exit {proc.returncode}: {tail}", elapsed
    if "__PASS__" not in proc.stdout:
        return False, "Missing __PASS__ sentinel", elapsed
    return True, "All assertions passed", elapsed


def run_terminal_task(task: TerminalTask, script: str) -> tuple[bool, str, float]:
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"bench_{task.task_id}_") as tmp:
        sandbox = Path(tmp)
        meta = task.setup(sandbox)
        try:
            proc = subprocess.run(
                ["bash", "-eo", "pipefail"],
                input=script + "\n",
                cwd=str(sandbox),
                capture_output=True,
                text=True,
                timeout=TERMINAL_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            return False, f"Bash script timed out after {TERMINAL_TIMEOUT:.1f}s", time.monotonic() - t0
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            tail = "\n".join(err.splitlines()[-8:])
            return False, f"Bash exit {proc.returncode}: {tail}", time.monotonic() - t0
        ok, msg = task.verify(sandbox, meta)
        return ok, msg, time.monotonic() - t0


# ---------------------------------------------------------------------------
# HTTP Client (llama.cpp OpenAI-compatible + Glimmer-CL)
# ---------------------------------------------------------------------------

def _post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} from {url}: {body[:400]}") from e


def query_model(
    base_url: str,
    prompt: str,
    system_prompt: str,
    thinking: bool,
    max_tokens: int,
    temperature: float,
    timeout: float,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    t0 = time.monotonic()
    resp = _post_json(url, payload, timeout)
    wall_s = time.monotonic() - t0

    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    if not content and reasoning:
        content = reasoning

    timings = resp.get("timings") or {}
    usage = resp.get("usage") or {}
    pred_n = timings.get("predicted_n") or usage.get("completion_tokens") or 0
    prompt_n = timings.get("prompt_n") or usage.get("prompt_tokens") or 0
    tok_per_s = timings.get("predicted_per_second")
    if tok_per_s is None and pred_n and wall_s > 0:
        tok_per_s = pred_n / wall_s

    return {
        "content": content,
        "reasoning_content": reasoning,
        "finish_reason": choice.get("finish_reason"),
        "predicted_tokens": int(pred_n),
        "prompt_tokens": int(prompt_n),
        "tok_per_s": float(tok_per_s) if tok_per_s is not None else 0.0,
        "wall_s": wall_s,
    }


def cl_feedback(base_url: str, goal_met: float, timeout: float = 30.0) -> dict[str, Any]:
    return _post_json(
        base_url.rstrip("/") + "/cl/feedback",
        {"goal_met": float(goal_met)},
        timeout,
    )


def cl_learn(
    base_url: str,
    text: str,
    passes: int = 3,
    weight_scale: float = 1.0,
    timeout: float = 180.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/cl/learn"
    payload = {"text": text, "passes": int(passes), "weight_scale": float(weight_scale)}
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            return _post_json(url, payload, timeout)
        except RuntimeError as e:
            last_err = e
            if "HTTP 503" in str(e) and attempt < 4:
                time.sleep(1.0)
                continue
            raise
    raise last_err  # type: ignore[misc]


def build_learning_text(suite: str, prompt: str, reference: str) -> str:
    if suite == "coding":
        return f"User:\n{prompt}\n\nAssistant:\n```python\n{reference}\n```"
    if suite == "terminal":
        return f"User:\n{prompt}\n\nAssistant:\n```bash\n{reference}\n```"
    return f"User:\n{prompt}\n\nAssistant:\n{reference}"


# ---------------------------------------------------------------------------
# Self-Test
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    print("Running self-test on all 26 reference solutions + negative checks...")
    failures = 0

    print(f"\n[Suite A: coding ({len(CODING_TASKS)} tasks)]")
    for task in CODING_TASKS:
        ok, msg, dt_s = run_coding_task(task, task.reference_code)
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {task.task_id:<18} ({dt_s*1000:6.1f} ms) - {msg}")
        if not ok:
            failures += 1

    # Negative AST checks
    bad_eval_ok, bad_eval_msg = check_ast_restrictions("def eval_expr(x): return eval(x)", forbidden_calls=("eval",))
    if bad_eval_ok:
        print("  [FAIL] neg_ast_eval - failed to reject eval()")
        failures += 1
    else:
        print(f"  [PASS] neg_ast_eval       (rejected: {bad_eval_msg})")
    bad_re_ok, bad_re_msg = check_ast_restrictions("import re\ndef is_match(s, p): return bool(re.fullmatch(p, s))", forbidden_imports=("re",))
    if bad_re_ok:
        print("  [FAIL] neg_ast_re - failed to reject import re")
        failures += 1
    else:
        print(f"  [PASS] neg_ast_re         (rejected: {bad_re_msg})")

    print(f"\n[Suite B: reasoning ({len(REASONING_TASKS)} tasks)]")
    for task in REASONING_TASKS:
        ok, msg = task.checker(task.reference_response)
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {task.task_id:<22} (expected={task.expected_display}) - {msg}")
        if not ok:
            failures += 1

    # Exhaustively verify Knights & Knaves uniqueness
    sols = []
    for a in (True, False):
        for b in (True, False):
            for c in (True, False):
                s_a = (not b)
                s_b = (a == c)
                s_c = (b != c)
                if s_a == a and s_b == b and s_c == c:
                    sols.append((a, b, c))
    if sols != [(True, False, False)]:
        print(f"  [FAIL] kk_uniqueness - expected [(True, False, False)], got {sols}")
        failures += 1
    else:
        print("  [PASS] kk_uniqueness          (unique solution: A=Knight, B=Knave, C=Knave)")

    print(f"\n[Suite C: terminal ({len(TERMINAL_TASKS)} tasks)]")
    for task in TERMINAL_TASKS:
        ok, msg, dt_s = run_terminal_task(task, task.reference_script)
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {task.task_id:<18} ({dt_s*1000:6.1f} ms) - {msg}")
        if not ok:
            failures += 1

    # Verify untouched sandboxes fail verification (no vacuous verifiers)
    for task in TERMINAL_TASKS:
        with tempfile.TemporaryDirectory(prefix=f"bench_neg_{task.task_id}_") as tmp:
            meta = task.setup(Path(tmp))
            ok, _ = task.verify(Path(tmp), meta)
            if ok:
                print(f"  [FAIL] neg_noop_{task.task_id} - unmodified sandbox passed!")
                failures += 1
    print(f"  [PASS] neg_noop_all       (all {len(TERMINAL_TASKS)} unmodified sandboxes fail verifier)")

    total = len(CODING_TASKS) + len(REASONING_TASKS) + len(TERMINAL_TASKS)
    print(f"\nSelf-test summary: {total - failures}/{total} passed, {failures} failures.")
    return 0 if failures == 0 else 1


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def compare_reports(path1: str, path2: str) -> int:
    r1 = json.loads(Path(path1).read_text(encoding="utf-8"))
    r2 = json.loads(Path(path2).read_text(encoding="utf-8"))
    t1 = r1.get("tag", Path(path1).stem)
    t2 = r2.get("tag", Path(path2).stem)

    def _stats(report: dict[str, Any], suite: str | None = None):
        items = report.get("results", [])
        if suite is not None:
            items = [x for x in items if x["suite"] == suite]
        n = len(items)
        p = sum(1 for x in items if x["passed"])
        toks = sum(x.get("predicted_tokens", 0) for x in items)
        gen_s = sum((x.get("predicted_tokens", 0) / x["tok_per_s"]) for x in items if x.get("tok_per_s", 0) > 0)
        tps = toks / gen_s if gen_s > 0 else 0.0
        return p, n, (100.0 * p / n if n else 0.0), tps

    suites = sorted({x["suite"] for x in r1.get("results", [])} | {x["suite"] for x in r2.get("results", [])})
    print(f"\nComparison: {t1}  ->  {t2}")
    print("-" * 78)
    print(f"{'Suite':<12} | {t1:>18} | {t2:>18} | {'Delta':>10} | {'tok/s':>10}")
    print("-" * 78)
    for s in [*suites, "OVERALL"]:
        k = None if s == "OVERALL" else s
        p1, n1, pct1, tps1 = _stats(r1, k)
        p2, n2, pct2, tps2 = _stats(r2, k)
        if s == "OVERALL":
            print("-" * 78)
        dp = pct2 - pct1
        dtps = tps2 - tps1
        print(f"{s:<12} | {p1:>2}/{n1:<2} ({pct1:5.1f}%)     | {p2:>2}/{n2:<2} ({pct2:5.1f}%)     | {dp:+6.1f} pp  | {dtps:+6.1f}")
    print("-" * 78)

    m1 = {x["task_id"]: x["passed"] for x in r1.get("results", [])}
    m2 = {x["task_id"]: x["passed"] for x in r2.get("results", [])}
    gained = [tid for tid in sorted(set(m1) & set(m2)) if not m1[tid] and m2[tid]]
    lost = [tid for tid in sorted(set(m1) & set(m2)) if m1[tid] and not m2[tid]]
    if gained:
        print(f"Improved ({len(gained)}): {', '.join(gained)}")
    if lost:
        print(f"Regressed ({len(lost)}): {', '.join(lost)}")
    if not gained and not lost:
        print("No task-level flips between runs.")
    print()
    return 0


# ---------------------------------------------------------------------------
# Main Evaluation Runner
# ---------------------------------------------------------------------------

def run_benchmark(args: argparse.Namespace) -> int:
    selected_suites = {s.strip().lower() for s in args.suites.split(",") if s.strip()}
    valid_suites = {"coding", "reasoning", "terminal"}
    unknown = selected_suites - valid_suites
    if unknown:
        print(f"Unknown suite(s): {sorted(unknown)}. Valid: {sorted(valid_suites)}", file=sys.stderr)
        return 2

    task_filter = {t.strip() for t in args.tasks.split(",") if t.strip()} if args.tasks else None
    tag = args.tag or dt.datetime.now().strftime("run_%Y%m%d_%H%M%S")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{tag}.json"

    thinking = args.thinking
    results: list[dict[str, Any]] = []
    failed_for_cl: list[tuple[str, str, str, str]] = []  # (suite, task_id, prompt, reference)

    plan: list[tuple[str, Any]] = []
    if "coding" in selected_suites:
        plan.extend(("coding", t) for t in CODING_TASKS if not task_filter or t.task_id in task_filter)
    if "reasoning" in selected_suites:
        plan.extend(("reasoning", t) for t in REASONING_TASKS if not task_filter or t.task_id in task_filter)
    if "terminal" in selected_suites:
        plan.extend(("terminal", t) for t in TERMINAL_TASKS if not task_filter or t.task_id in task_filter)

    if not plan:
        print("No tasks selected.", file=sys.stderr)
        return 2

    print(f"Starting benchmark tag={tag!r} url={args.url} thinking={thinking} tasks={len(plan)}")
    t_start = time.monotonic()

    sys_prompts = {
        "coding": "You are an expert Python programmer. Output clean, bug-free, efficient Python code in a single ```python code block.",
        "reasoning": "You are an expert mathematician and logician. Solve carefully and end with a line `FINAL: <answer>`.",
        "terminal": "You are an expert Linux engineer. Output a single self-contained ```bash code block that completes the task inside the current working directory.",
    }

    for idx, (suite, task) in enumerate(plan, 1):
        if args.max_tokens:
            max_toks = args.max_tokens
        elif suite == "reasoning":
            max_toks = 3072 if thinking else 768
        else:
            max_toks = 4096 if thinking else 1536

        try:
            gen = query_model(
                base_url=args.url,
                prompt=task.prompt,
                system_prompt=sys_prompts[suite],
                thinking=thinking,
                max_tokens=max_toks,
                temperature=args.temperature,
                timeout=args.timeout,
            )
            response_text = gen["content"]
            error_str = None
        except Exception as e:
            gen = {"content": "", "reasoning_content": "", "finish_reason": "error", "predicted_tokens": 0, "prompt_tokens": 0, "tok_per_s": 0.0, "wall_s": 0.0}
            response_text = ""
            error_str = str(e)

        verify_s = 0.0
        if error_str is not None:
            passed, msg = False, f"Model query failed: {error_str}"
            extracted = ""
        elif suite == "coding":
            extracted = extract_code_block(response_text, ("python", "py"))
            passed, msg, verify_s = run_coding_task(task, extracted)
        elif suite == "reasoning":
            extracted = _extract_final_answer(response_text) or ""
            t_v = time.monotonic()
            passed, msg = task.checker(response_text)
            verify_s = time.monotonic() - t_v
        else:
            extracted = extract_code_block(response_text, ("bash", "sh", "shell"))
            passed, msg, verify_s = run_terminal_task(task, extracted)

        mark = "PASS" if passed else "FAIL"
        print(
            f"[{idx:>2}/{len(plan)}] [{mark}] {suite:<9} {task.task_id:<22} "
            f"{gen['predicted_tokens']:>4} tok  {gen['tok_per_s']:5.1f} t/s  {gen['wall_s']:5.2f}s"
            + (f"  | {msg}" if (not passed or args.verbose) else "")
        )

        record = {
            "suite": suite,
            "task_id": task.task_id,
            "title": task.title,
            "passed": passed,
            "message": msg,
            "extracted": extracted,
            "response": response_text,
            "reasoning_content": gen["reasoning_content"],
            "finish_reason": gen["finish_reason"],
            "prompt_tokens": gen["prompt_tokens"],
            "predicted_tokens": gen["predicted_tokens"],
            "tok_per_s": round(gen["tok_per_s"], 2),
            "wall_s": round(gen["wall_s"], 3),
            "verify_s": round(verify_s, 3),
        }
        results.append(record)

        if not passed:
            if suite == "coding":
                ref = task.reference_code
            elif suite == "reasoning":
                ref = task.reference_response
            else:
                ref = task.reference_script
            failed_for_cl.append((suite, task.task_id, task.prompt, ref))

    total_wall = time.monotonic() - t_start

    # Summary table
    print("\n" + "=" * 64)
    print(f"Summary for tag={tag!r} (thinking={thinking}, wall={total_wall:.1f}s)")
    print("-" * 64)
    suite_summary: dict[str, Any] = {}
    for s in ("coding", "reasoning", "terminal"):
        items = [r for r in results if r["suite"] == s]
        if not items:
            continue
        p = sum(1 for r in items if r["passed"])
        n = len(items)
        toks = sum(r["predicted_tokens"] for r in items)
        gen_s = sum((r["predicted_tokens"] / r["tok_per_s"]) for r in items if r["tok_per_s"] > 0)
        tps = toks / gen_s if gen_s > 0 else 0.0
        print(f"  {s:<12}: {p:>2}/{n:<2} ({100.0*p/n:5.1f}%)   avg {tps:5.1f} tok/s   ({toks} tok)")
        suite_summary[s] = {"passed": p, "total": n, "pct": round(100.0 * p / n, 2), "tok_per_s": round(tps, 2), "tokens": toks}

    p_all = sum(1 for r in results if r["passed"])
    n_all = len(results)
    tok_all = sum(r["predicted_tokens"] for r in results)
    gen_all = sum((r["predicted_tokens"] / r["tok_per_s"]) for r in results if r["tok_per_s"] > 0)
    tps_all = tok_all / gen_all if gen_all > 0 else 0.0
    print("-" * 64)
    print(f"  {'OVERALL':<12}: {p_all:>2}/{n_all:<2} ({100.0*p_all/n_all:5.1f}%)   avg {tps_all:5.1f} tok/s   ({tok_all} tok)")
    print("=" * 64)

    # Continual learning on failures
    cl_log: list[dict[str, Any]] = []
    if args.learn_failures and failed_for_cl:
        print(f"\nRunning Glimmer-CL on {len(failed_for_cl)} failed task(s) (passes={args.learn_passes})...")
        for suite, tid, prompt, ref in failed_for_cl:
            try:
                fb0 = cl_feedback(args.url, 0.0, timeout=30.0)
                text = build_learning_text(suite, prompt, ref)
                lr = cl_learn(args.url, text, passes=args.learn_passes, timeout=max(120.0, args.timeout))
                fb1 = cl_feedback(args.url, 1.0, timeout=30.0)
                print(
                    f"  [CL OK] {suite:<9} {tid:<22} "
                    f"tokens={lr.get('tokens')} passes={lr.get('passes')} learned={lr.get('learned')}"
                )
                cl_log.append({
                    "suite": suite,
                    "task_id": tid,
                    "ok": True,
                    "feedback_before": fb0,
                    "learn": {k: lr.get(k) for k in ("ok", "tokens", "passes", "learned")},
                    "feedback_after": fb1,
                })
            except Exception as e:
                print(f"  [CL ERR] {suite:<9} {tid:<22} {e}")
                cl_log.append({"suite": suite, "task_id": tid, "ok": False, "error": str(e)})
    elif args.learn_failures:
        print("\nAll tasks passed — no failures to learn.")

    report = {
        "tag": tag,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "url": args.url,
        "thinking": thinking,
        "temperature": args.temperature,
        "max_tokens_override": args.max_tokens,
        "wall_s": round(total_wall, 3),
        "overall": {"passed": p_all, "total": n_all, "pct": round(100.0 * p_all / n_all, 2), "tok_per_s": round(tps_all, 2), "tokens": tok_all},
        "suites": suite_summary,
        "results": results,
        "cl_learning": cl_log,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved report to {out_path}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-execution benchmark & CL harness for Muse Glimmer 1.5 30B")
    p.add_argument("--url", default=DEFAULT_URL, help=f"Server base URL (default: {DEFAULT_URL})")
    p.add_argument("--tag", default=None, help="Tag name for saving report JSON in tools/bench_results/<tag>.json")
    p.add_argument("--suites", default="coding,reasoning,terminal", help="Comma-separated suites to run")
    p.add_argument("--tasks", default=None, help="Optional comma-separated task IDs to filter")
    think_group = p.add_mutually_exclusive_group()
    think_group.add_argument("--thinking", dest="thinking", action="store_true", help="Enable thinking mode")
    think_group.add_argument("--no-thinking", dest="thinking", action="store_false", help="Disable thinking mode (default)")
    p.set_defaults(thinking=False)
    p.add_argument("--max-tokens", type=int, default=None, help="Override max_tokens per request")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    p.add_argument("--timeout", type=float, default=180.0, help="HTTP request timeout in seconds (default: 180)")
    p.add_argument("--learn-failures", action="store_true", help="Run TD feedback + /cl/learn (passes=3) on failed tasks")
    p.add_argument("--learn-passes", type=int, default=3, help="Number of /cl/learn passes per failure (default: 3)")
    p.add_argument("--compare", nargs=2, metavar=("JSON1", "JSON2"), help="Compare two saved benchmark report JSONs")
    p.add_argument("--self-test", action="store_true", help="Verify all 26 reference solutions and negative checks locally")
    p.add_argument("--verbose", action="store_true", help="Print verification messages for passing tasks too")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.compare:
        return compare_reports(args.compare[0], args.compare[1])
    return run_benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
