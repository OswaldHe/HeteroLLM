#!/usr/bin/env python3
"""Timing helpers for a plain v++ link of a TAPA .xo (no RapidStream).

  xo_floorplan.py reset <in.xo> <out.xo> [stages]
      Pipeline the kernel reset per instance. TAPA's top (and every hierarchical task) feeds
      ap_rst_n straight into each task and FIFO, so one net from the shell's reset block fans out
      to every register of the kernel across all SLRs; a routed U55C build spent 8.8 ns on that
      net alone (no logic levels) and the clock scaled to ~100 MHz. Here every instance gets its
      own `stages`-deep register chain (equal depth, so all tasks still leave reset in the same
      cycle); the placer puts each chain next to its sinks and may replicate its last stage.

  xo_floorplan.py relay <in.xo> <out.xo> <spec.json>
      Replace each top-level FIFO whose producer and consumer sit in different pblocks of the
      spec by hl_relay_fifo (tools/hl_relay_fifo.v): register-to-register crossing with a credit
      ("almost full") return path instead of a full/empty handshake across SLRs in one cycle.
      Writes <out.xo>.relays.json, which `tcl` uses to pin each relay's parts.

  xo_floorplan.py tcl <spec.json> <out.tcl> [relays.json]
      Soft pblocks for kernel instances, one per entry of the spec:
        {"top": "dsa8_indexer_top",
         "pblocks": {"SLR1": ["d8_channel_0", "d8_channel_1"], "SLR0": ["d8_topk_0", ...]}}
      A pblock named SLR<n> covers die n of the U55C's dynamic region (site ranges from
      kernels/rapidstream/u55c_device.json); SLOT_X<i>Y<j> covers one slot. Instance names are
      TAPA instance paths below the kernel (a/b for a task inside hierarchical task a).
      Use with: v++ --link --vivado.prop run.impl_1.STEPS.PLACE_DESIGN.TCL.PRE=<out.tcl>
"""
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
DEVICE = os.path.join(HERE, "..", "..", "kernels", "rapidstream", "u55c_device.json")


def pipeline_reset(text: str, stages: int) -> tuple[str, int]:
    """Give each `.ap_rst_n(ap_rst_n)` / `.reset(~ap_rst_n)` connection its own reset chain."""
    conns = list(re.finditer(r"\.(ap_rst_n|reset)\(\s*(~?)\s*ap_rst_n\s*\)", text))
    if not conns:
        return text, 0
    decl = re.search(r"^.*\binput\s+(?:wire\s+)?ap_rst_n\s*;.*$", text, re.M)
    if not decl:
        raise ValueError("no `input ap_rst_n;` declaration")
    out, last, regs = [], 0, []
    for k, m in enumerate(conns):
        out.append(text[last:m.start()])
        out.append(f".{m.group(1)}({m.group(2)}__hl_rst_n_{k})")
        last = m.end()
        regs.append(
            f'(* shreg_extract = "no", max_fanout = 64 *) reg [{stages - 1}:0] __hl_rst_pipe_{k} = {stages}\'b0;\n'
            f"always @(posedge ap_clk) __hl_rst_pipe_{k} <= {{__hl_rst_pipe_{k}[{stages - 2}:0], ap_rst_n}};\n"
            f"wire __hl_rst_n_{k} = __hl_rst_pipe_{k}[{stages - 1}];\n")
    out.append(text[last:])
    body = "".join(out)
    decl = re.search(r"^.*\binput\s+(?:wire\s+)?ap_rst_n\s*;.*$", body, re.M)
    insert = "// per-instance reset pipelines (xo_floorplan.py reset)\n" + "".join(regs)
    return body[: decl.end() + 1] + insert + body[decl.end() + 1:], len(conns)


def pipeline_scalars(text: str, stages: int) -> tuple[str, int]:
    """In the top module (the one with control_s_axi), give each task instance's copy of a scalar
    argument (`.x(<inst>___x__q0)`, a wire from the AXI-Lite register) its own register chain: a
    register in SLR0 otherwise drives tasks two SLRs away in one cycle. The host writes the
    arguments in AXI-Lite transactions many kernel cycles before the one that sets ap_start, so a
    few cycles of delay are never observed."""
    if "control_s_axi" not in text:
        return text, 0
    # task ports only: `.x(x)` with the wire's own name is the FSM's output that drives it
    conns = [m for m in re.finditer(r"\.(\w+)\(\s*(\w+___\w+__q0)\s*\)", text) if m.group(1) != m.group(2)]
    if not conns:
        return text, 0
    out, last, regs = [], 0, []
    for k, m in enumerate(conns):
        wire = m.group(2)
        w = re.search(rf"^\s*wire\s*(\[[^\]]+\])?\s*{re.escape(wire)}\s*;", text, re.M)
        if not w:
            raise ValueError(f"no declaration of {wire}")
        width = w.group(1) or ""
        out.append(text[last:m.start()])
        out.append(f".{m.group(1)}(__hl_arg_{k}_{stages - 1})")
        last = m.end()
        chain = [f'(* shreg_extract = "no" *) reg {width} __hl_arg_{k}_{i};\n' for i in range(stages)]
        chain.append(f"always @(posedge ap_clk) begin __hl_arg_{k}_0 <= {wire}; "
                     + " ".join(f"__hl_arg_{k}_{i} <= __hl_arg_{k}_{i - 1};" for i in range(1, stages)) + " end\n")
        regs += chain
    out.append(text[last:])
    body = "".join(out)
    # after the last wire declaration, so that every source wire is declared before its use
    decls = list(re.finditer(r"^\s*wire\b[^;]*;\s*$", body, re.M))
    at = decls[-1].end() + 1
    insert = "// per-instance scalar argument pipelines (xo_floorplan.py reset)\n" + "".join(regs)
    return body[:at] + insert + body[at:], len(conns)


def cmd_reset(src: str, dst: str, stages: int = 3) -> None:
    total = 0
    with zipfile.ZipFile(src) as zin, tempfile.NamedTemporaryFile(suffix=".xo", delete=False) as tmp:
        with zipfile.ZipFile(tmp, "w") as zout:
            for info in zin.infolist():
                data = zin.read(info.filename)
                if info.filename.endswith(".v") and "/src/" in info.filename:
                    text = data.decode()
                    if "__hl_rst_pipe_" not in text:
                        new, n = pipeline_reset(text, stages)
                        if n:
                            total += n
                            print(f"{info.filename.rsplit('/', 1)[-1]}: {n} instance resets pipelined")
                            text = new
                    if "__hl_arg_" not in text:
                        new, n = pipeline_scalars(text, stages)
                        if n:
                            print(f"{info.filename.rsplit('/', 1)[-1]}: {n} scalar argument connections pipelined")
                            text = new
                    data = text.encode()
                zout.writestr(info, data)
        tmp_path = tmp.name
    shutil.move(tmp_path, dst)
    print(f"{dst}: {total} reset connections pipelined ({stages} stages)")


INST_RE = re.compile(r"^([A-Za-z_]\w*)\n(#\((?:.|\n)*?\n\)\n)?([A-Za-z_]\w*)\n\((.*?)\n\);", re.M | re.S)


def stream_ends(text: str) -> dict:
    """FIFO instance -> (producer instance, consumer instance), from the wire names TAPA uses."""
    fifos, writers, readers = set(), {}, {}
    for m in INST_RE.finditer(text):
        mod, inst, body = m.group(1), m.group(3), m.group(4)
        if mod in ("fifo", "hl_relay_fifo"):
            fifos.add(inst)
            continue
        for w in re.findall(r"\(\s*([A-Za-z_]\w*)__din\s*\)", body):
            writers[w] = inst
        for w in re.findall(r"\(\s*([A-Za-z_]\w*)__dout\s*\)", body):
            readers[w] = inst
    return {f: (writers.get(f), readers.get(f)) for f in fifos}


def cmd_relay(src: str, dst: str, spec_path: str) -> None:
    spec = json.load(open(spec_path))
    top = spec["top"]
    where = {c: pb for pb, cells in spec["pblocks"].items() for c in cells}
    relay_src = open(os.path.join(HERE, "hl_relay_fifo.v")).read()
    relays = {}
    with zipfile.ZipFile(src) as zin, tempfile.NamedTemporaryFile(suffix=".xo", delete=False) as tmp:
        with zipfile.ZipFile(tmp, "w") as zout:
            for info in zin.infolist():
                data = zin.read(info.filename)
                name = info.filename.rsplit("/", 1)[-1]
                if "/src/" in info.filename and name == f"{top}.v":
                    text = data.decode()
                    for fifo, (prod, cons) in stream_ends(text).items():
                        a, b = where.get(prod), where.get(cons)
                        if a and b and a != b:
                            relays[fifo] = [a, b]
                            text = re.sub(rf"^fifo(\n#\((?:.|\n)*?\n\)\n{re.escape(fifo)}\n\()",
                                          r"hl_relay_fifo\1", text, count=1, flags=re.M)
                    data = text.encode()
                elif "/src/" in info.filename and name == "fifo.v" and "module hl_relay_fifo" not in data.decode():
                    data = (data.decode() + "\n" + relay_src).encode()
                zout.writestr(info, data)
        tmp_path = tmp.name
    shutil.move(tmp_path, dst)
    json.dump(relays, open(dst + ".relays.json", "w"), indent=1)
    print(f"{dst}: {len(relays)} relays: " + ", ".join(f"{f} {a}->{b}" for f, (a, b) in sorted(relays.items())))


def slot_ranges() -> dict:
    dev = json.load(open(DEVICE))
    out = {}
    for s in dev["slots"]:
        add = next(r for r in s["pblock_ranges"] if r.startswith("-add"))
        rem = [r for r in s["pblock_ranges"] if r.startswith("-remove")]
        out[f"SLOT_X{s['x']}Y{s['y']}"] = [add] + rem
        out.setdefault(f"SLR{s['y']}", [add])  # the -add list covers the whole die
    return out


def cmd_tcl(spec_path: str, dst: str, relays_path: str = "") -> None:
    spec = json.load(open(spec_path))
    top, ranges = spec["top"], slot_ranges()
    spec = {**spec, "pblocks": {k: list(v) for k, v in spec["pblocks"].items()}}
    if relays_path and os.path.exists(relays_path):
        for fifo, (a, b) in json.load(open(relays_path)).items():
            spec["pblocks"][a].append(f"{fifo}/p")
            spec["pblocks"][b].append(f"{fifo}/c")
            # SLR<n> and SLOT_X<i>Y<n> both end in their SLR: across two boundaries the middle
            # stage goes to an SLR1 pblock (the slot in the SLR2 end's column if the spec has one)
            if abs(int(a[-1]) - int(b[-1])) == 2:
                far = a if a[-1] == "2" else b
                mids = [n for n in spec["pblocks"] if n[-1] == "1"]
                mids.sort(key=lambda n: (n != far.replace("Y2", "Y1"), n != "SLR1"))
                if mids:
                    spec["pblocks"][mids[0]].append(f"{fifo}/m")
    lines = [f"# Pblocks for {top} (tools/xo_floorplan.py tcl {os.path.basename(spec_path)})"]
    for name, cells in spec["pblocks"].items():
        pb = f"hl_{name}"
        lines += [f"create_pblock {pb}",
                  f"set_property IS_SOFT {int(spec.get('soft', True))} [get_pblocks {pb}]",
                  f"set_property PARENT pblock_dynamic_region [get_pblocks {pb}]"]
        lines += [f"resize_pblock {pb} {r}" for r in ranges[name]]
        for c in cells:
            path = f"*/{top}/inst/{c}"
            lines.append(f"set cs [get_cells -hierarchical -quiet -filter {{NAME =~ \"{path}\"}}]")
            lines.append(f"if {{[llength $cs] == 0}} {{ puts \"WARNING: xo_floorplan: no cell {path}\" }} "
                         f"else {{ add_cells_to_pblock {pb} $cs }}")
    open(dst, "w").write("\n".join(lines) + "\n")
    print(f"{dst}: {len(spec['pblocks'])} pblocks")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "reset":
        cmd_reset(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 3)
    elif len(sys.argv) == 5 and sys.argv[1] == "relay":
        cmd_relay(sys.argv[2], sys.argv[3], sys.argv[4])
    elif len(sys.argv) in (4, 5) and sys.argv[1] == "tcl":
        cmd_tcl(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) == 5 else "")
    else:
        sys.exit(__doc__)
