#!/usr/bin/env python3
"""Simulation-only copy of a TAPA .xo with behavioral floating-point models.

Vitis HLS instantiates the Xilinx Floating-Point IP for every float operator, and
RTL co-simulation elaborates each instance from its .xci into the IP's gate-level
netlist (DSP48 primitives in VHDL). A kernel with a few dozen float units then
simulates at microseconds of design time per hour. This tool replaces each
supported IP instance in the .xo with a behavioral Verilog module of the same name
and ports that has the instance's configured latency and clock enable, so the
simulated cycle counts are unchanged:

  add / subtract / multiply / divide  single precision, round to nearest even: the
                                      operands are widened to double, combined and
                                      rounded once (exact for these operations)
  fixed to float                      two's complement, any width, round to nearest even
  compare                             fixed or programmable condition
  exponential                         double exp rounded to single (the IP is
                                      faithfully rounded: may differ by 1 ulp)

Like the IP, subnormal inputs read as zero and subnormal results flush to zero.
Other operators keep their IP. The copy is for co-simulation only (no v++ link).

  sim_float_models.py IN.xo OUT.xo
"""
import json
import os
import pathlib
import shutil
import sys
import tempfile
import zipfile

SINGLE = (8, 24)

HELPERS = r"""
  // single -> double bits (subnormal inputs read as zero)
  function [63:0] f2d(input [31:0] f);
    begin
      if (f[30:23] == 8'd0) f2d = {f[31], 63'd0};
      else if (f[30:23] == 8'hff) f2d = {f[31], 11'h7ff, f[22:0], 29'd0};
      else f2d = {f[31], {3'd0, f[30:23]} + 11'd896, f[22:0], 29'd0};
    end
  endfunction
  // double -> single bits, round to nearest even; results below the normal range flush to zero
  function [31:0] d2f(input [63:0] d);
    integer ue;
    reg [24:0] r;
    begin
      if (d[62:52] == 11'h7ff) d2f = {d[63], 8'hff, (d[51:0] != 0) ? {1'b1, d[50:29]} : 23'd0};
      else if (d[62:52] == 11'd0) d2f = {d[63], 31'd0};
      else begin
        ue = d[62:52];
        ue = ue - 1023;
        r = {2'b01, d[51:29]};
        if (d[28] && ((|d[27:0]) || d[29])) r = r + 25'd1;
        if (r[24]) begin ue = ue + 1; r = r >> 1; end
        if (ue > 127) d2f = {d[63], 8'hff, 23'd0};
        else if (ue < -126) d2f = {d[63], 31'd0};
        else d2f = {d[63], ue[7:0] + 8'd127, r[22:0]};
      end
    end
  endfunction
  function is_nan(input [31:0] f);
    is_nan = (f[30:23] == 8'hff) && (f[22:0] != 0);
  endfunction
  function is_zero(input [31:0] f);
    is_zero = (f[30:23] == 8'd0);
  endfunction
  function is_inf(input [31:0] f);
    is_inf = (f[30:23] == 8'hff) && (f[22:0] == 0);
  endfunction
"""

CMP = {  # fixed compare operations -> {gt, eq, lt} mask (0: unordered)
    "Unordered": 0b000, "Less_Than": 0b001, "Equal": 0b010, "Less_Than_Or_Equal": 0b011,
    "Greater_Than": 0b100, "Not_Equal": 0b101, "Greater_Than_Or_Equal": 0b110,
}


def params(xci):
    p = json.load(open(xci))["ip_inst"]["parameters"]["component_parameters"]
    return {k: v[0]["value"] for k, v in p.items()}


def width8(w):
    return (w + 7) // 8 * 8


def model(name, p):
    """Verilog source of a behavioral model of IP instance `name`, or None if unsupported."""
    op = p.get("Operation_Type")
    if p.get("Flow_Control", "NonBlocking") != "NonBlocking" or p.get("Has_RESULT_TREADY") == "true":
        return None
    if p.get("Has_ARESETn") == "true" or p.get("C_Has_UNDERFLOW", "false") == "true":
        return None
    lat = int(p.get("C_Latency", "0"))
    aclken = p.get("Has_ACLKEN") == "true" and lat > 0
    fmt = lambda pre: (int(p[f"C_{pre}_Exponent_Width"]), int(p[f"C_{pre}_Fraction_Width"]))
    a_t, r_t = p.get("A_Precision_Type"), p.get("Result_Precision_Type")
    ports, body = [], []
    a_w = 32
    b = opn = False
    rw = 32
    if op in ("Add_Subtract", "Multiply", "Divide"):
        if fmt("A") != SINGLE or fmt("Result") != SINGLE:
            return None
        b = True
        a_r = "$bitstoreal(f2d(s_axis_a_tdata))"
        b_r = "$bitstoreal(f2d(s_axis_b_tdata))"
        if op == "Add_Subtract":
            sub = {"Add": "1'b0", "Subtract": "1'b1"}.get(p.get("Add_Sub_Value"))
            if sub is None:
                opn, sub = True, "s_axis_operation_tdata[0]"
            body.append(f"  wire [31:0] res = d2f($realtobits({sub} ? {a_r} - {b_r} : {a_r} + {b_r}));")
        elif op == "Multiply":
            body.append(f"  wire [31:0] res = d2f($realtobits({a_r} * {b_r}));")
        else:  # x / 0 and 0 / 0 explicitly (simulators differ on real division by zero)
            body.append(
                "  wire [31:0] res = is_zero(s_axis_b_tdata)\n"
                "      ? ((is_zero(s_axis_a_tdata) || is_nan(s_axis_a_tdata)) ? 32'h7fc00000\n"
                "         : {s_axis_a_tdata[31] ^ s_axis_b_tdata[31], 31'h7f800000})\n"
                "      : (is_inf(s_axis_a_tdata) && is_inf(s_axis_b_tdata)) ? 32'h7fc00000\n"
                f"      : d2f($realtobits({a_r} / {b_r}));")
    elif op == "Exponential":
        if fmt("A") != SINGLE or fmt("Result") != SINGLE:
            return None
        body.append("  wire [31:0] res = d2f($realtobits($exp($bitstoreal(f2d(s_axis_a_tdata)))));")
    elif op == "Compare":
        if fmt("A") != SINGLE:
            return None
        b, rw = True, 8
        c = p.get("C_Compare_Operation")
        if c == "Programmable":
            opn, mask = True, "s_axis_operation_tdata[5:3]"
        elif c in CMP:
            mask = f"3'd{CMP[c]}"
        else:
            return None
        a_r = "$bitstoreal(f2d(s_axis_a_tdata))"
        b_r = "$bitstoreal(f2d(s_axis_b_tdata))"
        body.append(f"  wire [2:0] cmp_mask = {mask};")
        body.append(
            "  wire [7:0] res = {7'd0, (is_nan(s_axis_a_tdata) || is_nan(s_axis_b_tdata)) ? (cmp_mask == 3'd0)\n"
            f"      : ((cmp_mask[2] && ({a_r} > {b_r})) || (cmp_mask[1] && ({a_r} == {b_r})) ||\n"
            f"         (cmp_mask[0] && ({a_r} < {b_r})))}};")
    elif op == "Fixed_to_float":
        if fmt("Result") != SINGLE:
            return None
        iw, fw = fmt("A")
        w = iw + fw
        a_w = width8(w)
        body.append(f"""  function [31:0] i2f(input [{w - 1}:0] x);
    reg [{w - 1}:0] mag;
    reg [24:0] r;
    reg s, sticky;
    integer pos, k, e;
    begin
      if (x == 0) i2f = 32'd0;
      else begin
        s = x[{w - 1}];
        mag = s ? (~x + 1'b1) : x;
        pos = {w - 1};
        while (mag[pos] == 1'b0) pos = pos - 1;
        if (pos <= 23) r = mag << (23 - pos);
        else begin
          r = mag >> (pos - 23);
          sticky = 1'b0;
          for (k = 0; k < pos - 24; k = k + 1) sticky = sticky | mag[k];
          if (mag[pos - 24] && (sticky || r[0])) r = r + 25'd1;
          if (r[24]) begin r = r >> 1; pos = pos + 1; end
        end
        e = pos - {fw} + 127;
        if (e > 254) i2f = {{s, 8'hff, 23'd0}};
        else if (e < 1) i2f = {{s, 31'd0}};
        else i2f = {{s, e[7:0], r[22:0]}};
      end
    end
  endfunction
  wire [31:0] res = i2f(s_axis_a_tdata[{w - 1}:0]);""")
    else:
        return None
    if lat > 0:
        ports.append("input  wire aclk")
        if aclken:
            ports.append("input  wire aclken")
    ports += ["input  wire s_axis_a_tvalid", f"input  wire [{a_w - 1}:0] s_axis_a_tdata"]
    if b:
        ports += ["input  wire s_axis_b_tvalid", "input  wire [31:0] s_axis_b_tdata"]
    if opn:
        ports += ["input  wire s_axis_operation_tvalid", "input  wire [7:0] s_axis_operation_tdata"]
    ports += ["output wire m_axis_result_tvalid", f"output wire [{rw - 1}:0] m_axis_result_tdata"]
    vin = " && ".join(["s_axis_a_tvalid"] + (["s_axis_b_tvalid"] if b else []) +
                      (["s_axis_operation_tvalid"] if opn else []))
    if lat == 0:
        tail = f"""  assign m_axis_result_tdata = res;
  assign m_axis_result_tvalid = {vin};"""
    else:
        en = "aclken" if aclken else "1'b1"
        tail = f"""  reg [{rw - 1}:0] pipe [0:{lat - 1}];
  reg [{lat - 1}:0] vpipe = {lat}'d0;
  integer i;
  always @(posedge aclk) begin
    if ({en}) begin
      pipe[0] <= res;
      vpipe[0] <= {vin};
      for (i = 1; i < {lat}; i = i + 1) begin
        pipe[i] <= pipe[i - 1];
        vpipe[i] <= vpipe[i - 1];
      end
    end
  end
  assign m_axis_result_tdata = pipe[{lat - 1}];
  assign m_axis_result_tvalid = vpipe[{lat - 1}];"""
    port_list = ",\n  ".join(ports)
    return f"""`timescale 1ns/1ps
// Behavioral co-simulation model of Xilinx Floating-Point IP instance {name}
// ({op}, latency {lat}), generated by toolchain/tools/sim_float_models.py.
module {name} (
  {port_list}
);
{HELPERS}
{chr(10).join(body)}
{tail}
endmodule
"""


def convert(src, dst):
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="simfp."))
    try:
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        replaced, kept = [], []
        for xci in sorted(tmp.rglob("*.xci")):
            name = xci.stem
            v = model(name, params(xci))
            if v is None:
                kept.append(name)
                continue
            ip_dir = xci.parent
            (ip_dir.parent / f"{name}.v").write_text(v)
            shutil.rmtree(ip_dir) if ip_dir.name == name else xci.unlink()
            replaced.append(name)
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(tmp.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(tmp).as_posix())
        print(f"{dst}: {len(replaced)} float IP instances as behavioral models"
              + (f", kept {', '.join(kept)}" if kept else ""))
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    convert(sys.argv[1], sys.argv[2])
