#!/usr/bin/env python3
"""Give the TAPA async_mmap adapters that one task only reads (or only writes) no
user ports for the other channel, in a .xo, in place.

TAPA instantiates every tapa::async_mmap argument as an `async_mmap` adapter with
a read and a write channel, even when the task only reads (or only writes) it.
The task ties the unused requests off (`assign <arg>_write_addr_s_write = 1'b0;`).
RapidStream (tapaopt) prunes the task's side of the unused channel, but keeps the
adapter's ports and feeds them from zero-area glue cells that the floorplanner
may put dies away: Engram's 24 read-only ports had their 256-bit write-data and
64-bit write-address FIFOs pipelined from SLR2 to the adapters in SLR0, which
asked for 150-220% of the die-crossing wires, and the design did not route.
Disabling the channel with the adapter's own parameter is not enough (the slot
hierarchy is kept, so the pipeline registers outside the adapter's slot stay),
and tapaopt refuses constants on adapter ports.

This adds two modules to async_mmap.v, generated from TAPA's async_mmap:
async_mmap_ro (no write-channel user ports, EnableWriteChannel = 0) and
async_mmap_wo (no read-channel user ports, EnableReadChannel = 0). An adapter
whose task never issues a write request (write_addr_write and write_data_write
tied to 1'b0 in the task's RTL) becomes an async_mmap_ro; one whose task never
issues a read request becomes an async_mmap_wo. The nets of the removed ports
are cut; the task's ports for that channel are left open (the task never uses
them). The AXI side of the adapter is unchanged.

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

# adapter-side user ports of each channel, with their widths
CHANNEL_PORTS = {
    "Write": {
        "write_addr_din": ("input", "[AddrWidth-1:0]"), "write_addr_write": ("input", ""),
        "write_addr_full_n": ("output", ""), "write_data_din": ("input", "[DataWidth-1:0]"),
        "write_data_write": ("input", ""), "write_data_full_n": ("output", ""),
        "write_resp_dout": ("output", "[7:0]"), "write_resp_read": ("input", ""),
        "write_resp_empty_n": ("output", ""),
    },
    "Read": {
        "read_addr_din": ("input", "[AddrWidth-1:0]"), "read_addr_write": ("input", ""),
        "read_addr_full_n": ("output", ""), "read_data_dout": ("output", "[DataWidth-1:0]"),
        "read_data_read": ("input", ""), "read_data_empty_n": ("output", ""),
    },
}
VARIANT = {"Write": "async_mmap_ro", "Read": "async_mmap_wo"}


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


def variant_module(src, channel):
    """async_mmap without the user ports of `channel` ("Write" or "Read")."""
    m = re.search(r"^module async_mmap #\(.*?^endmodule[^\n]*", src, re.M | re.S)
    text = m.group(0)
    head_end = text.index("\n);") + 3
    head, body = text[:head_end], text[head_end:]
    prefix = channel.lower() + "_"
    head = head.replace("module async_mmap #(", f"module {VARIANT[channel]} #(", 1)
    head = re.sub(rf"(parameter Enable{channel}Channel\s*=\s*)1", r"\g<1>0", head)
    head = re.sub(rf"^\s*// pragma RS handshake valid={prefix}\w+.*\n", "", head, flags=re.M)
    for port in CHANNEL_PORTS[channel]:
        head = re.sub(rf"^\s*(input|output)\s+wire\s*(\[[^\]]*\])?\s*{port}\s*,?[^\n]*\n", "", head, flags=re.M)
    lines = head.split("\n")  # no comma after the last port (comment lines may follow it)
    i = len(lines) - 2
    while not lines[i].strip() or lines[i].strip().startswith("//"):
        i -= 1
    lines[i] = re.sub(r",(\s*(//.*)?)$", r"\1", lines[i])
    head = "\n".join(lines)
    decls = "\n  // user ports of the disabled channel (removed by xo_readonly_mmap.py)\n"
    for port, (direction, width) in CHANNEL_PORTS[channel].items():
        w = f"{width} " if width else ""
        decls += f"  wire {w}{port}" + (" = 0;\n" if direction == "input" else ";\n")
    body = body.replace("endmodule  // async_mmap", f"endmodule  // {VARIANT[channel]}")
    return head + decls + body


def fix_top(text, modules):
    insts = list(instances(text))
    edits, cut = [], {}
    for m, ports in insts:
        if m.group("mod") != "async_mmap":
            continue
        name = m.group("name")
        unused = [ch for ch, reqs in (("Write", ("write_addr_write", "write_data_write")),
                                      ("Read", ("read_addr_write",)))
                  if all(tied_off(ports.get(p), insts, modules, name) for p in reqs)]
        if len(unused) != 1:
            continue
        ch = unused[0]
        edits.append((m.start("mod"), m.end("mod"), VARIANT[ch]))
        for p in CHANNEL_PORTS[ch]:
            if re.fullmatch(r"\w+", ports.get(p, "")):
                cut[ports[p]] = name
        print(f"  {name}: {VARIANT[ch]}")
    for start, end, new in sorted(edits, reverse=True):
        text = text[:start] + new + text[end:]

    def line(m):
        port, expr = m.group(2), m.group(3)
        nets = [n for n in cut if re.search(rf"\b{n}\b", expr)]
        if not nets:
            return m.group(0)
        if expr == nets[0] and any(port in ps for ps in CHANNEL_PORTS.values()):
            return None  # the adapter's port: removed
        return f"{m.group(1)}.{port}(){m.group(4)}"  # the task's port: left open

    out = []
    for ln in text.split("\n"):
        m = re.fullmatch(r"(\s*)\.(\w+)\((.*)\)(,?)\s*", ln)
        new = line(m) if m else ln
        if new is not None:
            out.append(new)
    text = "\n".join(out)
    text = re.sub(r",(\s*\n\);)", r"\1", text)  # a removed last connection leaves a comma
    return text, len(edits), {ch for ch in VARIANT if VARIANT[ch] in {e[2] for e in edits}}


def fix_xo(path):
    with zipfile.ZipFile(path) as zin:
        infos = zin.infolist()
        files = {i.filename: zin.read(i.filename) for i in infos}
    modules = {fn.rsplit("/", 1)[-1][:-2]: data.decode(errors="replace")
               for fn, data in files.items() if fn.endswith(".v") and "/src/" in fn}
    changed = 0
    for fn, data in list(files.items()):
        if not (fn.endswith(".v") and "/src/" in fn and b"\nasync_mmap\n" in data):
            continue
        new, n, channels = fix_top(data.decode(), modules)
        if not n:
            continue
        files[fn] = new.encode()
        changed += n
        print(f"{path}: {fn}: {n} adapters")
        mm = fn.rsplit("/", 1)[0] + "/async_mmap.v"
        src = files[mm].decode()
        for ch in sorted(channels):
            if f"module {VARIANT[ch]} " not in src:
                src += "\n\n" + variant_module(src, ch) + "\n"
        files[mm] = src.encode()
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
            print(f"{xo}: no one-sided async_mmap")
