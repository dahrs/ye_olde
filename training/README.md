# training/

Fine-tuning the translation model on a cloud GPU (spec §14). Nothing here runs on
the Pi except the smoke test below; the Pi prepares the data and scores the results.

| File | What it is |
|---|---|
| `finetune_seq2seq.py` | Standalone training script (`torch` + `transformers` only, no `ye_olde` import). Trains, checkpoints, resumes, then translates the evaluation samples. |
| `kaggle_finetune.ipynb` | Kaggle notebook that finds the uploaded dataset and runs the script. |
| `kernel-metadata.template.json` | For pushing the notebook with the Kaggle command-line tool (replace `KAGGLE_USERNAME`). |

## The whole loop

1. On the Pi: `python scripts/build_splits.py`, then
   `python scripts/export_training_data.py --name ye-olde-train`. This writes
   `data/training/ye-olde-train/` and `data/training/ye-olde-train.zip` (74 MB on
   2026-12-31: 533k training pairs; the test split is never exported, only the
   evaluation samples in `eval_items/`).
2. On Kaggle: upload the zip as a private dataset named `ye-olde-train`, open
   `kaggle_finetune.ipynb` in a new notebook, set **Accelerator: GPU T4 x2** and
   **Internet: on**, add the dataset as an input, and run it with **Save Version →
   Save & Run All (Commit)** so it runs with the browser closed (up to 12 hours).
3. Download `predictions.zip` from the version's Output tab, unzip its
   `predictions/*.jsonl` into `eval/outputs/translations/` on the Pi, and score them
   next to the pipeline with `eval/score_translations.py`.
4. If a run stops at the 12-hour limit before finishing, add the previous
   version's output as an input to a new run and set `RESUME_FROM` in the notebook
   to its `run/checkpoint` folder.

## One-time Kaggle setup (needs the account owner)

1. Create an account at kaggle.com (signing in with Google works).
2. **Verify a phone number**: Settings → Phone verification. Without it Kaggle
   gives no GPU and no internet access in notebooks.
3. To let the Pi upload the dataset and start runs itself (no file transfers by
   hand), create an API token: Settings → API → **Create New Token**. Kaggle
   shows a token starting `KGAT_` once. Put it on the Pi in
   `~/.kaggle/access_token` (one line, then `chmod 600 ~/.kaggle/access_token`).
   Never paste it into a chat, a commit or a command line. The `kaggle`
   command-line tool comes with the `training` extra
   (`uv sync --extra dev --extra ingest --extra training`); check it with
   `uv run kaggle datasets list --mine`.

Without a token, do steps 2-3 of "The whole loop" in the browser; the zip is at
`/media/dahrs/My_passport/ye_olde-training/ye-olde-train.zip` on the reference Pi.

## Expected cost and time (estimates, not measured)

mT5-base in fp32 on two T4s: roughly 10-15 hours per pass over the 533k pairs, so
one Kaggle session covers most of an epoch; `--max-train 100000` gives a first
score in about 3 hours. Kaggle's free quota is about 30 GPU hours a week. T5-family
models overflow in fp16 and the T4 has no bf16, hence fp32; on an A100 pass `--bf16`.

## Smoke test on the Pi (CPU, tiny random model)

```bash
python scripts/export_training_data.py --name smoke --max-train 64
.venv/bin/python training/finetune_seq2seq.py --data-dir data/training/smoke --output-dir /tmp/smoke \
    --model hf-internal-testing/tiny-random-T5ForConditionalGeneration --batch-size 4 --grad-accum 1 \
    --max-steps 20 --eval-every 10 --save-every 10 --dev-size 8 --lr 1e-2 --num-beams 1 \
    --max-source-tokens 64 --max-target-tokens 16
```

Checked 2026-12-31: dev loss falls (10.4 → 8.6 in 100 steps), a checkpoint
resumes at the right step, and predictions are written for every evaluation sample.
