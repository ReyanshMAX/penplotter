# penplotter

Bambu P1S with a pen on the toolhead writes text on paper in the owner's handwriting. Pipeline: text -> pen strokes (mm) -> humanize -> G-code. Demo for his engineering teacher. Owner: Reyansh (high school, blunt/dense communication, no filler).

Current scope: handwriting generation + G-code only. Paper position is assumed fixed (top ~256 mm of a Letter sheet). Feeder, overhead camera, PDF->LLM->answers are deferred (see BUILD.md phases 5-6).

State: everything is verified in simulation only. No printer has run any of this. Hardware facts are listed UNVERIFIED in docs/HARDWARE.md.

## Read first
1. STATUS.md (current state; do not infer progress from code)
2. BUILD.md (next phase + acceptance criteria)

## Routing
| task | read |
|---|---|
| anything on the printer, pen mount, calibration, job submission | docs/HARDWARE.md |
| strokes -> G-code, page layout, humanize, config | docs/PIPELINE.md |
| neural model, glyph bank, template/photo extraction | docs/HANDWRITING.md |
| why something was chosen / what was rejected | DECISIONS.md |
| anything unspecified or ambiguous | OPEN_QUESTIONS.md |

## Repo
```
config.py  gcode.py  layout.py  humanize.py  strokes.py  hwsynth.py  glyphbank.py  quality.py  preview.py  preview_glyphbank.py  demo.py
weights/hw.npz  styles/*.npy          # Graves net weights + priming styles (numpy only, no TF at runtime)
template/   make_template.py -> handwriting_template.pdf + layout.json (4 pages, 297 boxes)
extract/    photos/p1..p4.jpg (originals), rectify.py, extract.py -> bank.json, lined.py -> lined.json, spacing.py -> spacing.json + runs.json, runs_ok.json (approved by eye)
tests/test_gcode.py   out/ (demo outputs)
```

## Commands
```
pip install --break-system-packages -r requirements.txt
python3 -I tests/test_gcode.py                      # must print "ok: ..."
python3 -I tests/test_glyphbank.py                  # must print "ok: ..."
python3 -I preview_glyphbank.py                     # out/glyphbank_*.png, judged by eye
python3 -I preview_compare.py                       # out/compare_real_generated.png, real lines vs generated
python3 -I demo.py                                  # writes out/demo.gcode, out/demo_replay.png
cd extract && python3 -I rectify.py && python3 -I extract.py && python3 -I lined.py && python3 -I spacing.py   # photos -> bank, lined, spacing, runs .json
```
`python3 -I` ignores cwd: in ad-hoc snippets add the repo root with `sys.path.insert(0, ...)`.
Page space: mm, origin top-left, y down. Glyph-bank space: mm, baseline y=0, y up.

## Standing rules

1. **Read STATUS.md first.** It is the current state of the build. Do not infer
   progress from the codebase.
2. **Specs are source of truth.** If the implementation must deviate from a spec
   doc, update that doc in the same change. A stale spec is worse than no spec.
3. **Never invent unspecified behavior.** If a requirement is missing, ambiguous,
   or contradicts another doc, stop and ask. Add it to OPEN_QUESTIONS.md. Do not
   pick a reasonable-sounding default and proceed.
4. **Do not relitigate DECISIONS.md.** Those choices are settled with reasons
   recorded. Reopen one only if new information directly invalidates the stated
   reason, and say which reason and why.

## Project rules
- Never emit G-code to a real printer from this repo. Generating files is fine; running them is the owner's call after docs/HARDWARE.md checks.
- The default header contains `G28`. Do not remove the UNVERIFIED flag until homing with a pen is confirmed.
- Writing style for docs/READMEs/commits: plain, no overselling, no invented features. Say "unverified" where it is.
- Do not mention sleep or tell the owner to rest.
- Update STATUS.md at the end of every meaningful unit of work.
