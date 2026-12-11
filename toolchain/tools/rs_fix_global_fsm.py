#!/usr/bin/env python3
"""Fix RapidStream's global FSM in a generated .xo, in place.

RapidStream (rapidstream-tapaopt) replaces TAPA's control with a global FSM
(__global_fsm_<top>_fsm.v) and one FSM unit per task. Each task FSM holds its
done state (is_done = 1) until it sees the global FSM's `global_fsm_ap_done`,
then returns to idle so the next ap_start can start the task again. The global
FSM declares that output but never assigns it, so it is undriven (0): after the
first run every task stays done, the next ap_start sees all is_done at once and
raises ap_done immediately, and no task runs again until the FPGA is
reprogrammed. On the U55C that read as "works only in the first process after a
bitstream load": later calls returned at once without reading or writing memory.

This drives global_fsm_ap_done with the global FSM's own done (state 2'b10).

    rs_fix_global_fsm.py <updated.xo> [...]
"""
import re
import shutil
import sys
import tempfile
import zipfile


def fix_text(text: str) -> str:
    if re.search(r"assign\s+global_fsm_ap_done\s*=", text):
        return text
    if "output global_fsm_ap_done" not in text and "global_fsm_ap_done," not in text:
        raise ValueError("no global_fsm_ap_done port: not a RapidStream global FSM")
    done = "ap_done__q0" if re.search(r"\bap_done__q0\b", text) else "(tapa_state == 2'b10)"
    line = f"    assign global_fsm_ap_done = {done};  // fixed by rs_fix_global_fsm.py\n"
    anchor = re.search(r"^\s*assign\s+global_fsm_ap_start\s*=.*$", text, re.M)
    if anchor:
        return text[: anchor.end() + 1] + line + text[anchor.end() + 1:]
    end = text.rfind("endmodule")
    if end < 0:
        raise ValueError("no endmodule")
    return text[:end] + line + text[end:]


def fix_xo(path: str) -> int:
    fixed = 0
    with zipfile.ZipFile(path) as zin, tempfile.NamedTemporaryFile(suffix=".xo", delete=False) as tmp:
        with zipfile.ZipFile(tmp, "w") as zout:
            for info in zin.infolist():
                data = zin.read(info.filename)
                name = info.filename.rsplit("/", 1)[-1]
                if name.startswith("__global_fsm_") and name.endswith(".v"):
                    new = fix_text(data.decode()).encode()
                    if new != data:
                        fixed += 1
                        print(f"{path}: {info.filename}: global_fsm_ap_done now driven")
                    data = new
                zout.writestr(info, data)
        tmp_path = tmp.name
    shutil.move(tmp_path, path)
    return fixed


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for xo in sys.argv[1:]:
        if fix_xo(xo) == 0:
            print(f"{xo}: nothing to fix")
