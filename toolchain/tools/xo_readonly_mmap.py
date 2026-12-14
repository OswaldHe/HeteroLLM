#!/usr/bin/env python3
"""Disable the unused channels of TAPA async_mmap adapters in a .xo, in place.

TAPA instantiates every tapa::async_mmap argument as an `async_mmap` adapter with
both a read and a write channel, even when the task only reads (or only writes)
it. The task ties the unused requests off (`assign <arg>_write_addr_s_write =
1'b0;`), but the adapter, its 256/512-bit FIFOs and the AXI channel stay in the
design. RapidStream then floorplans the adapter's per-channel pass-through cells
on their own: they have no area, and the floorplanner may place an unused
channel's cell two dies away and pipeline the data bus there and back. With
the 24 read-only ports of the Engram kernel this asked for 150-220% of the
die-crossing wires and the design did not route.

The adapter already has parameters for this (EnableReadChannel /
EnableWriteChannel: the relay stations of a disabled channel become constants
and their inputs are left unread), so Vivado removes the dead paths. This sets
EnableWriteChannel(0) on each adapter whose task never issues a write request
(write_addr_write and write_data_write tied to 1'b0 in the task's RTL), and
EnableReadChannel(0) on each whose task never issues a read request.

    xo_readonly_mmap.py <kernel.xo> [...]
"""
import re
import shutil
import sys
import tempfile
import zipfile

INST = re.compile(
    r"^(?P<mod>\w+)\n(?:#\((?P<params>.*?)\n\)\n)?(?P<name>\w+)\n\((?P<ports>.*?)\n\);",
    re.M | re.S,
)
PORT = re.compile(r"\.(\w+)\((.*?)\)\s*,?\s*$", re.M)


def instances(text):
    for m in INST.finditer(text):
        ports = {p: e.strip() for p, e in PORT.findall(m.group("ports"))}
        yield m, ports


def tied_off(net, insts, modules, adapter):
    """True if the task port driving `net` is assigned 1'b0 in the task's RTL."""
    if not net or not re.fullmatch(r"\w+", net):
        return False
    for m, ports in insts:
        if m.group("name") == adapter:
            continue
        for port, expr in ports.items():
            if expr == net:
                src = modules.get(m.group("mod"))
                return bool(src and re.search(rf"assign\s+{port}\s*=\s*1'b0\s*;", src))
    return False


def fix_top(text, modules):
    insts = list(instances(text))
    edits = []
    for m, ports in insts:
        if m.group("mod") != "async_mmap":
            continue
        name, params = m.group("name"), m.group("params") or ""
        add = []
        if "EnableWriteChannel" not in params and all(
            tied_off(ports.get(p), insts, modules, name) for p in ("write_addr_write", "write_data_write")
        ):
            add.append("EnableWriteChannel(0)")
        if "EnableReadChannel" not in params and tied_off(ports.get("read_addr_write"), insts, modules, name):
            add.append("EnableReadChannel(0)")
        if add and m.group("params") is not None:
            edits.append((m.start("params"), m.end("params"), params.rstrip() + ",\n  ." + ",\n  .".join(add)))
            print(f"  {name}: {', '.join(add)}")
    for start, end, new in sorted(edits, reverse=True):
        text = text[:start] + new + text[end:]
    return text, len(edits)


def fix_xo(path):
    with zipfile.ZipFile(path) as zin:
        files = {i.filename: zin.read(i.filename) for i in zin.infolist()}
        infos = zin.infolist()
    modules = {}
    for fn, data in files.items():
        if fn.endswith(".v") and "/src/" in fn:
            modules[fn.rsplit("/", 1)[-1][:-2]] = data.decode(errors="replace")
    changed = 0
    for fn, data in files.items():
        if fn.endswith(".v") and "/src/" in fn and b"\nasync_mmap\n" in data:
            new, n = fix_top(data.decode(), modules)
            if n:
                files[fn] = new.encode()
                changed += n
                print(f"{path}: {fn}: {n} adapters")
    if changed:
        with tempfile.NamedTemporaryFile(suffix=".xo", delete=False) as tmp, zipfile.ZipFile(tmp, "w") as zout:
            for info in infos:
                zout.writestr(info, files[info.filename])
            tmp_path = tmp.name
        shutil.move(tmp_path, path)
    return changed


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for xo in sys.argv[1:]:
        if fix_xo(xo) == 0:
            print(f"{xo}: no unused async_mmap channel")
