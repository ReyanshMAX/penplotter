# DECISIONS

| ID | Decision | Chosen | Rejected | Reason | Date | Status |
|---|---|---|---|---|---|---|
| D1 | Paper coverage | Write only top ~256 mm of a Letter sheet | Full 279 mm sheet | P1S Y travel is ~256 mm; owner chose this | 2026-12-15 | settled |
| D2 | Scope now | G-code generation + handwriting only; fixed paper position | Build feeder/camera first | Feeder parts not owned; handwriting quality is the demo's core | 2026-12-15 | settled |
| D3 | Runtime for neural model | numpy inference from exported npz | TensorFlow at runtime; porting to torch | TF1 checkpoint is awkward to run; numpy has no dependency pain and is fast enough | 2026-12-15 | settled |
| D4 | Neural base model | sjvasquez/handwriting-synthesis (Graves) | HF `willalexm/text2ink` (CC BY-NC 4.0, untested, huggingface.co blocked in sandbox) | Available and working; text2ink not downloadable here, digit accuracy unknown | 2026-12-17 | open to revisit if owner can download it |
| D5 | Quality gate | NLL ranking of samples | OCR (PP-OCR/rapidocr) | OCR scored clean cursive 0.3-0.6, useless | 2026-12-17 | settled |
| D6 | Symbols the net lacks | Procedural glyphs inserted at pen-up gaps | Delete placeholder ink by char index | Attention leads the pen; deleting by index cut previous letters' tails | 2026-12-18 | superseded by D8 for the glyph backend |
| D7 | Long text | <=26-char chunks, best-of-N | Whole-line sampling | Model drifts/garbles on long strings | 2026-12-18 | settled |
| D8 | Handwriting source | Glyph bank from owner's own handwriting (template -> photos -> skeleton paths) | Keep neural only; train a model on his data | Net garbles digits and lacks symbols; owner wants his own style; a few hundred samples is too little to train a net | 2026-12-23 | settled |
| D9 | Stroke representation | Single-line centerline paths (skeleton) | Outline/filled shapes | Pen draws a line; centerline maps directly to G-code | 2026-12-23 | settled |
| D10 | Template geometry | 4 black registration squares + printed boxes, light-grey guides | Free-form sheet; ArUco markers | Homography to page mm is simple and worked on all 4 photos; guides must drop out of the ink mask | 2026-12-23 | settled |
| D11 | Pen up/down | Bed Z move (P1S bed moves in Z), pen mount needs spring compliance | Servo pen lift | No toolhead servo; keep stock hardware | 2026-12-15 | unverified on hardware |
| D12 | Docs location | Specs live in this repo | Google Drive | Handoff to Claude Code needs files in the repo | 2026-12-23 | settled |
| D13 | "+" glyph (was Q8) | Keep the owner's, re-extract `+` and `*` with spur threshold 0.7 mm | Procedural plus | His ink is a normal plus; the 1.1 mm threshold deleted its ~1.0 mm arms | 2026-12-24 | settled |
| D14 | Letter spacing (was Q5) | Pair gaps measured on page 3/4 lines | Whole-word samples; one tuned gap | Works for any text | 2026-12-24 | settled |
| D15 | Connected letters | Real joined pieces cut from his lines, at his measured join rate; generated curve only for pairs without a sample that he joins at least 50% of the time | No joins; generated curves for every pair | Owner asked for joins and sent notebook pages; generated joins on rarely joined pairs misread ("Fakse") | 2026-12-25 | settled |
| D16 | Line pitch on blank paper | 7.14 mm (college ruling, as in his notebook) | 9.5 mm, chosen earlier for 3.0 mm letters | Letters are now 2.46 mm (D19) and touching lines are redrawn: 0 of 120 test paragraphs touch | 2026-12-25 | settled |
| D17 | Letter heights (was Q13) | From page 3/4 lines | As written in the boxes; snap to baseline | Boxed "x" floats 1.2-1.4 mm, in his lines it sits on the line | 2026-12-24 | settled |
| D18 | Which cut pieces are used | Only ids listed in `extract/runs_ok.json`, approved by eye | Automatic by fit score | A wrong cut would write a wrong letter; good scores still included bad cuts | 2026-12-25 | settled |
| D19 | Letter size | His real line size, `x_height_mm` 2.46. Later the size follows the paper being written on (phase 5) | 3.0 mm | Owner's choice; height and width per character then match his notebook pages | 2026-12-25 | settled |
| D20 | How jobs reach the printer | From the owner's laptop, through Bambu Studio as a `.gcode.3mf` | microSD card | Owner does not want to use a card; other P1S plotter projects report this route works | 2026-12-25 | unverified on hardware |
| D21 | Holding the paper | Tape for now; custom rig later | - | Owner's choice | 2026-12-25 | settled |
