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
