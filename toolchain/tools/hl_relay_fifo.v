// A TAPA-compatible FIFO for a stream that crosses SLRs (tools/xo_floorplan.py relay).
// Same ports as TAPA's `fifo`; three placeable parts so that every net between them is
// register to register:
//   p (producer side): TAPA's 2-deep fifo, the send stage, the last credit stage
//   m (middle):        one register stage each way (pinned to the middle SLR for SLR0 <-> SLR2)
//   c (consumer side): the first credit stage and a 16-deep first-word-fall-through fifo
// Each part keeps its hierarchy: broadcast streams carry identical data, and the optimizer
// otherwise merges their relays across instances (their pblock pins then find no cell).
// Credit: c reports "almost full" (>= 9 of 16 entries); with 3 forward and 3 backward register
// stages at most 6 more words are in flight when the producer sees it, so c never overflows.
`default_nettype none

(* keep_hierarchy = "yes" *) module hl_relay_p #(parameter DATA_WIDTH = 32) (
  input  wire clk, input wire reset,
  output wire if_full_n, input wire if_write_ce, input wire if_write, input wire [DATA_WIDTH-1:0] if_din,
  output reg  [DATA_WIDTH-1:0] fwd_d, output reg fwd_v,
  input  wire bwd_af
);
  wire a_empty_n;
  wire [DATA_WIDTH-1:0] a_dout;
  (* shreg_extract = "no" *) reg af_q;
  wire send = a_empty_n && !af_q;
  fifo #(.DATA_WIDTH(DATA_WIDTH), .ADDR_WIDTH(1), .DEPTH(2)) a (
    .clk(clk), .reset(reset),
    .if_full_n(if_full_n), .if_write_ce(if_write_ce), .if_write(if_write), .if_din(if_din),
    .if_empty_n(a_empty_n), .if_read_ce(1'b1), .if_read(send), .if_dout(a_dout));
  always @(posedge clk) begin
    fwd_d <= a_dout;
    if (reset) begin fwd_v <= 1'b0; af_q <= 1'b1; end
    else begin fwd_v <= send; af_q <= bwd_af; end
  end
endmodule

(* keep_hierarchy = "yes" *) module hl_relay_m #(parameter DATA_WIDTH = 32) (
  input  wire clk, input wire reset,
  input  wire [DATA_WIDTH-1:0] in_d, input wire in_v, output reg [DATA_WIDTH-1:0] out_d, output reg out_v,
  input  wire in_af, output reg out_af
);
  always @(posedge clk) begin
    out_d <= in_d;
    if (reset) begin out_v <= 1'b0; out_af <= 1'b1; end
    else begin out_v <= in_v; out_af <= in_af; end
  end
endmodule

(* keep_hierarchy = "yes" *) module hl_relay_c #(parameter DATA_WIDTH = 32) (
  input  wire clk, input wire reset,
  input  wire [DATA_WIDTH-1:0] fwd_d, input wire fwd_v, output reg bwd_af,
  output wire if_empty_n, input wire if_read_ce, input wire if_read, output wire [DATA_WIDTH-1:0] if_dout
);
  localparam DEPTH = 16, AF = 9;
  (* shreg_extract = "no" *) reg [DATA_WIDTH-1:0] in_d;
  reg in_v;
  (* ram_style = "distributed" *) reg [DATA_WIDTH-1:0] mem [0:DEPTH-1];
  reg [3:0] wr, rd;
  reg [4:0] count;
  wire pop = if_read && count != 0;
  assign if_empty_n = count != 0;
  assign if_dout = mem[rd];
  always @(posedge clk) begin
    in_d <= fwd_d;
    if (in_v) mem[wr] <= in_d;
    if (reset) begin
      in_v <= 1'b0; wr <= 0; rd <= 0; count <= 0; bwd_af <= 1'b1;
    end else begin
      in_v <= fwd_v;
      if (in_v) wr <= wr + 1'b1;
      if (pop) rd <= rd + 1'b1;
      count <= count + (in_v ? 5'd1 : 5'd0) - (pop ? 5'd1 : 5'd0);
      bwd_af <= (count + (in_v ? 5'd1 : 5'd0)) >= AF;
    end
  end
endmodule

module hl_relay_fifo #(
  parameter DATA_WIDTH = 32,
  parameter ADDR_WIDTH = 5,
  parameter DEPTH      = 32
) (
  input  wire clk,
  input  wire reset,
  output wire                  if_full_n,
  input  wire                  if_write_ce,
  input  wire                  if_write,
  input  wire [DATA_WIDTH-1:0] if_din,
  output wire                  if_empty_n,
  input  wire                  if_read_ce,
  input  wire                  if_read,
  output wire [DATA_WIDTH-1:0] if_dout
);
  wire [DATA_WIDTH-1:0] d_pm, d_mc;
  wire v_pm, v_mc, af_cm, af_mp;
  hl_relay_p #(.DATA_WIDTH(DATA_WIDTH)) p (
    .clk(clk), .reset(reset), .if_full_n(if_full_n), .if_write_ce(if_write_ce), .if_write(if_write),
    .if_din(if_din), .fwd_d(d_pm), .fwd_v(v_pm), .bwd_af(af_mp));
  hl_relay_m #(.DATA_WIDTH(DATA_WIDTH)) m (
    .clk(clk), .reset(reset), .in_d(d_pm), .in_v(v_pm), .out_d(d_mc), .out_v(v_mc), .in_af(af_cm), .out_af(af_mp));
  hl_relay_c #(.DATA_WIDTH(DATA_WIDTH)) c (
    .clk(clk), .reset(reset), .fwd_d(d_mc), .fwd_v(v_mc), .bwd_af(af_cm),
    .if_empty_n(if_empty_n), .if_read_ce(if_read_ce), .if_read(if_read), .if_dout(if_dout));
endmodule

`default_nettype wire
