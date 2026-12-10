#!/usr/bin/env python3
"""Code injection for performance counting (HeteroLLM, Section V-A).

Rewrites a kernel-library source file so that the functional definition of
every stage (``run_ref_kernel`` bodies and ``ref_*`` helpers) records its
arithmetic operations, grouped by precision, into the active
``heterollm::perf::Session``:

* each statement is preceded (or, for declarations, followed) by
  ``HL_PERF_OPS(<op>, decltype(<lhs>), n)``; the precision is the type of the
  assigned variable, so ``float acc += q * k`` counts one f32 MAC;
* conditions of ``if`` / ``else if`` / ``while`` are rewritten to
  ``((perf::tick(Op::CMP, n), ...), (cond))`` and are counted every time they
  are evaluated (comparisons inside comparators passed to std algorithms are
  therefore counted too);
* address arithmetic inside ``[]`` and loop headers is not counted.

Usage: inject_counters.py <in.cpp> <out.cpp>
"""
import re
import sys

OPS = ("ADD", "MUL", "MAC", "DIV", "EXP", "LOG", "SQRT", "CMP", "OTHER")

FUNCS = {
    "exp": "EXP", "expf": "EXP", "exp2": "EXP", "pow": "EXP", "powf": "EXP",
    "log": "LOG", "logf": "LOG", "log2": "LOG", "log10": "LOG", "log1p": "LOG",
    "sqrt": "SQRT", "sqrtf": "SQRT", "rsqrt": "SQRT",
    "sin": "OTHER", "cos": "OTHER", "tan": "OTHER", "tanh": "OTHER", "sinf": "OTHER", "cosf": "OTHER",
    "fabs": "OTHER", "abs": "OTHER", "floor": "OTHER", "ceil": "OTHER", "round": "OTHER",
    "fma": "MAC", "fmaf": "MAC",
    "max": "CMP", "min": "CMP", "fmax": "CMP", "fmin": "CMP",
}

FUNC_HEAD = re.compile(r"(?:^|\n)[^\n;{}#]*?\b((?:\w+::)*(?:run_ref_kernel|ref_\w+))\s*\(")
TYPE_WORD = r"(?:float|double|int|unsigned|long|short|char|bool|void|auto|size_t|u?int\d+_t|[A-Z]\w*)"


def strip_literals(s):
    s = re.sub(r'"(?:\\.|[^"\\])*"', '""', s)
    return re.sub(r"'(?:\\.|[^'\\])*'", "''", s)


def strip_comment(line):
    i = line.find("//")
    return line if i < 0 else line[:i]


def normalize(expr):
    """Remove everything that is not counted arithmetic."""
    s = strip_literals(expr)
    prev = None
    while prev != s:  # address arithmetic inside [] (also nested) is not counted
        prev = s
        s = re.sub(r"\[[^\[\]]*\]", "\x01", s)
    s = s.replace("\x01", "[]")
    s = re.sub(r"\b(?:static|reinterpret|const|dynamic)_cast\s*<[^<>]*>", "", s)
    prev = None
    while prev != s:  # template arguments (written without a space before '<')
        prev = s
        s = re.sub(r"(?<=\w)<[\w:\s,\*]*>", "", s)
    s = re.sub(r"(\b" + TYPE_WORD + r"\s*)[\*&]+(\s*\w+\s*[=;,)])", r"\1 \2", s)  # pointer/ref declarators
    s = s.replace("->", " . ").replace("++", "  ").replace("--", "  ")
    s = s.replace("&&", "  ").replace("||", "  ")
    s = re.sub(r"\d+\.?\d*[eE][+-]?\d+[fF]?", "1", s)  # 1e-5 -> 1
    return s


def count_ops(expr):
    s = normalize(expr)
    c = dict.fromkeys(OPS, 0)
    for fn, op in FUNCS.items():
        n = len(re.findall(r"(?<![\w.])(?:std::)?" + fn + r"\s*\(", s))
        c[op] += n
        s = re.sub(r"(?<![\w.])(?:std::)?" + fn + r"\s*\(", "(", s)
    for tok, op in (("<<=", "OTHER"), (">>=", "OTHER"), ("<<", "OTHER"), (">>", "OTHER"),
                    ("<=", "CMP"), (">=", "CMP"), ("==", "CMP"), ("!=", "CMP"),
                    ("+=", "ADD"), ("-=", "ADD"), ("*=", "MUL"), ("/=", "DIV"), ("%=", "DIV"), ("^=", "OTHER")):
        c[op] += s.count(tok)
        s = s.replace(tok, "  ")
    c["CMP"] += len(re.findall(r"\s<\s|\s>\s", s))
    operand_l, operand_r = r"[\w\)\]]", r"[\w\(\[\.]"
    for tok, op in (("*", "MUL"), ("/", "DIV"), ("%", "DIV"), ("+", "ADD"), ("-", "ADD")):
        c[op] += len(re.findall(operand_l + r"\s*" + re.escape(tok) + r"\s*" + operand_r, s))
    c["OTHER"] += len(re.findall(r"\s[\^|&]\s", s))
    return c


def split_assignment(stmt):
    """Return (lhs, op, rhs) for the first top-level assignment, else None."""
    depth = 0
    i = 0
    while i < len(stmt):
        ch = stmt[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0:
            for op in ("+=", "-=", "*=", "/=", "%=", "^=", "="):
                if stmt.startswith(op, i):
                    prev = stmt[i - 1] if i else ""
                    nxt = stmt[i + len(op)] if i + len(op) < len(stmt) else ""
                    if op == "=" and (prev in "=!<>+-*/%^&|" or nxt == "="):
                        break
                    return stmt[:i].strip(), op, stmt[i + len(op):].strip().rstrip(";")
        i += 1
    return None


def top_level_split(expr, sep):
    """Split `expr` at top-level (unparenthesized) occurrences of the one-char `sep`."""
    parts, depth, cur = [], 0, ""
    for ch in expr:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return parts


DECL = re.compile(r"^(?:(?:const|static|constexpr)\s+)*" + TYPE_WORD + r"(?:<[^=]*>)?\s*[\*&]?\s+(\w+)$")


def instrument_statement(stmt, indent):
    """Return (before_lines, after_lines) for one statement."""
    code = strip_literals(stmt.strip())
    if not code or code.startswith(("for", "case", "break", "continue", "goto", "HL_PERF_")):
        return [], []
    extra_before, extra_after = [], []
    counts = count_ops(code)
    if code.startswith("return"):
        prec, place = None, "before"
    else:
        asg = split_assignment(code)
        if asg is None:
            prec, place = None, "before"
        else:
            lhs, op, rhs = asg
            m = DECL.match(lhs)
            if m:
                prec, place = m.group(1), "after"
            else:
                prec, place = lhs, "before"
            # `x += a * b` is one multiply-accumulate at the precision of its multiplicands.
            rhs_ops = count_ops(rhs)
            if op == "+=" and rhs_ops["MUL"] == 1 and sum(rhs_ops.values()) == 1:
                counts["ADD"] -= 1
                counts["MUL"] -= 1
                mac_prec = top_level_split(rhs, "*")[0].strip()
                mac_line = f"{indent}HL_PERF_OPS(MAC, decltype({mac_prec}), 1);"
                if place == "before":
                    extra_before.append(mac_line)
                else:
                    extra_after.append(mac_line)
    lines = []
    for op in OPS:
        n = counts[op]
        if n <= 0:
            continue
        if prec is None:
            lines.append(f"{indent}HL_PERF_OPS_DEFAULT({op}, {n});")
        else:
            lines.append(f"{indent}HL_PERF_OPS({op}, decltype({prec}), {n});")
    return (extra_before + lines, extra_after) if place == "before" else (extra_before, lines + extra_after)


CONTROL = re.compile(r"^(\s*(?:\}\s*)?(?:else\s+)?(?:if|while)\s*)\(")


def instrument_control(line):
    m = CONTROL.match(line)
    start = m.end() - 1
    depth = 0
    for j in range(start, len(line)):
        if line[j] == "(":
            depth += 1
        elif line[j] == ")":
            depth -= 1
            if depth == 0:
                break
    else:
        return line  # condition spans lines: leave it uncounted
    cond = line[start + 1:j]
    counts = count_ops(cond)
    ticks = [f"::heterollm::perf::tick(::heterollm::perf::Op::{op}, {n})" for op, n in counts.items() if n > 0]
    if not ticks:
        return line
    return line[:start] + "((" + ", ".join(ticks) + "), (" + cond + "))" + line[j + 1:]


def instrument_body(body):
    out = []
    pending = []  # lines of a statement spanning several lines
    for raw in body.split("\n"):
        code = strip_comment(raw).strip()
        indent = raw[: len(raw) - len(raw.lstrip())]
        if CONTROL.match(strip_comment(raw)):
            out.append(instrument_control(raw))
            continue
        if pending or (code and not code.endswith((";", "{", "}")) and not code.startswith(("#", "for", "}", "{"))):
            pending.append(raw)
            if code.endswith(";"):
                stmt = " ".join(strip_comment(l).strip() for l in pending)
                first_indent = pending[0][: len(pending[0]) - len(pending[0].lstrip())]
                before, after = instrument_statement(stmt, first_indent)
                out.extend(before + pending + after)
                pending = []
            continue
        if code.endswith(";") and not code.startswith("for"):
            before, after = instrument_statement(code, indent)
            out.extend(before + [raw] + after)
        else:
            out.append(raw)
    out.extend(pending)
    return "\n".join(out)


def find_matching(src, open_idx, open_ch="{", close_ch="}"):
    depth = 0
    for i in range(open_idx, len(src)):
        if src[i] == open_ch:
            depth += 1
        elif src[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("unbalanced braces")


def inject(src):
    out, pos, count = [], 0, 0
    for m in FUNC_HEAD.finditer(src):
        if m.start() < pos:
            continue
        paren = src.index("(", m.end(1))
        close = find_matching(src, paren, "(", ")")
        after = src[close + 1:].lstrip()
        if not after.startswith(("{", "const {", "override {")):
            continue  # declaration or call, not a definition
        body_open = src.index("{", close)
        body_close = find_matching(src, body_open)
        out.append(src[pos:body_open + 1])
        out.append(instrument_body(src[body_open + 1:body_close]))
        pos = body_close
        count += 1
    out.append(src[pos:])
    header = ("// AUTO-GENERATED by tools/inject_counters.py -- performance-counting build.\n"
              "#include \"heterollm/perf.h\"\n")
    return header + "".join(out), count


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1]) as f:
        src = f.read()
    text, n = inject(src)  # relative includes resolve through -Ilibrary
    with open(sys.argv[2], "w") as f:
        f.write(text)
    print(f"[inject_counters] {sys.argv[1]}: instrumented {n} functions -> {sys.argv[2]}")


if __name__ == "__main__":
    main()
