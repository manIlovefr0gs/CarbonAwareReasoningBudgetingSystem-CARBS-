#[
#set text(size: 8.5pt)
#table(
  columns: (auto, 1fr, 1fr, 1fr, 1fr, 1fr),
  stroke: none,
  inset: (x: 4pt, y: 3.5pt),
  align: (x, y) => if x == 0 { left + horizon } else { center + horizon },
  table.hline(stroke: 0.8pt),
  table.header([*Weighting*], [*Most accurate policy*], [*τ = 1*], [*τ = 2*], [*τ = 5*], [*τ = 10*]),
  table.hline(stroke: 0.5pt),
  table.cell(colspan: 6, fill: luma(238))[*R1-Distill-Qwen-1.5B*],
  [Equal weights (main case)], [+30.3 % \ +1.1 #text(size: 0.85em, fill: luma(90), "[-5.5, +7.6]")], [+61.6 % \ +1.9 #text(size: 0.85em, fill: luma(90), "[-3.7, +7.5]")], [+71.8 % \ +1.9 #text(size: 0.85em, fill: luma(90), "[-3.5, +7.2]")], [+81.9 % \ -0.3 #text(size: 0.85em, fill: luma(90), "[-5.9, +5.5]")], [+88.6 % \ -5.9 #text(size: 0.85em, fill: luma(90), "[-12.1, +1.0]")],
  table.cell(colspan: 6, fill: luma(238))[*R1-Distill-Qwen-7B*],
  [Equal weights (main case)], [-76.4 % \ +6.1 #text(size: 0.85em, fill: luma(90), "[-1.4, +13.3]")], [-28.4 % \ +4.8 #text(size: 0.85em, fill: luma(90), "[-1.7, +11.1]")], [-2.0 % \ +3.9 #text(size: 0.85em, fill: luma(90), "[-2.2, +9.9]")], [+41.6 % \ +1.4 #text(size: 0.85em, fill: luma(90), "[-5.0, +7.4]")], [+67.3 % \ -4.0 #text(size: 0.85em, fill: luma(90), "[-10.3, +2.6]")],
  table.cell(colspan: 6, fill: luma(238))[*R1-Distill-Llama-8B*],
  [Equal weights (main case)], [-94.6 % \ -0.9 #text(size: 0.85em, fill: luma(90), "[-8.1, +6.0]")], [+13.6 % \ -3.7 #text(size: 0.85em, fill: luma(90), "[-11.6, +3.6]")], [+43.3 % \ -4.2 #text(size: 0.85em, fill: luma(90), "[-11.7, +2.9]")], [+66.0 % \ -5.2 #text(size: 0.85em, fill: luma(90), "[-12.6, +1.4]")], [+78.8 % \ -5.6 #text(size: 0.85em, fill: luma(90), "[-12.7, +0.8]")],
  table.hline(stroke: 0.8pt),
)
]
