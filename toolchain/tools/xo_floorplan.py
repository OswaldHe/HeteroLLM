#!/usr/bin/env python3
"""Timing helpers for a plain v++ link of a TAPA .xo (no RapidStream).

  xo_floorplan.py reset <in.xo> <out.xo> [stages]
      Pipeline the kernel reset per instance. TAPA's top (and every hierarchical task) feeds
      ap_rst_n straight into each task and FIFO, so one net from the shell's reset block fans out
      to every register of the kernel across all SLRs; a routed U55C build spent 8.8 ns on that
      net alone (no logic levels) and the clock scaled to ~100 MHz. Here every instance gets its
      own `stages`-deep register chain (equal depth, so all tasks still leave reset in the same
      cycle); the placer puts each chain next to its sinks and may replicate its last stage.

  xo_floorplan.py tcl <spec.json> <out.tcl>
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
                            data = new.encode()
                zout.writestr(info, data)
        tmp_path = tmp.name
    shutil.move(tmp_path, dst)
    print(f"{dst}: {total} reset connections pipelined ({stages} stages)")


def slot_ranges() -> dict:
    dev = json.load(open(DEVICE))
    out = {}
    for s in dev["slots"]:
        add = next(r for r in s["pblock_ranges"] if r.startswith("-add"))
        rem = [r for r in s["pblock_ranges"] if r.startswith("-remove")]
        out[f"SLOT_X{s['x']}Y{s['y']}"] = [add] + rem
        out.setdefault(f"SLR{s['y']}", [add])  # the -add list covers the whole die
    return out


def cmd_tcl(spec_path: str, dst: str) -> None:
    spec = json.load(open(spec_path))
    top, ranges = spec["top"], slot_ranges()
    lines = [f"# Soft pblocks for {top} (tools/xo_floorplan.py tcl {os.path.basename(spec_path)})"]
    for name, cells in spec["pblocks"].items():
        pb = f"hl_{name}"
        lines += [f"create_pblock {pb}",
                  f"set_property IS_SOFT 1 [get_pblocks {pb}]",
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
    elif len(sys.argv) == 4 and sys.argv[1] == "tcl":
        cmd_tcl(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
