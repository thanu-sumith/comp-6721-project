# Running the pairwise DeBERTa experiments on Kaggle GPUs

Two runs, in parallel on Kaggle's free **GPU T4 x2**:
- a text-only ablation (`--no-features`, seed 42)
- a second seed of the full model (seed 43)

The local test partition is never scored.

The seed-43 run is the project's **latest DeBERTa model** and is stored in `results/deberta_pairwise/`.
The text-only run is kept as a check in `results/deberta_checks/text_only_seed42/`.
`behaviour/behaviour_tests_kaggle.ipynb` ran the behaviour tests on these models and on the
Mac repeat run (`results/deberta_checks/repeat_run_seed42/`).

1. `./kaggle/build_bundle.sh` creates `kaggle/bundle/comp6721-deberta-bundle.zip` (about 212 MB).
   It holds the code, the team's split files and the pinned DeBERTa-v3-xsmall snapshot, so
   the notebook needs no internet.
2. On kaggle.com, go to **Datasets → New Dataset**, upload the zip, name it
   `comp6721-deberta-bundle`, and keep it **Private**.
3. Go to **Code → New Notebook → File → Import Notebook** and choose
   `kaggle/pairwise_deberta_kaggle.ipynb`.
4. In the notebook sidebar, use **Add Input** to add the dataset from step 2 and the
   `llm-classification-finetuning` competition.
5. Set **Settings → Accelerator** to **GPU T4 x2**.
6. Click **Save Version → Save & Run All (Commit)**. The run continues in the background,
   so the browser can be closed.
7. When it finishes, download `results.zip` from the version's **Output** tab and unzip it
   into the repository root.

The first cell checks that the split files exist and that `train.csv` has the same
fingerprint as the team's copy. The second cell runs an 8-update pilot so that any problem
fails within minutes.

To use the CLI instead: set up a Kaggle API token, replace `YOUR_KAGGLE_USERNAME` in
`kernel-metadata.json`, then upload the dataset and run
`kaggle kernels push -p kaggle`.

## Local-test predictions for the final model

`kaggle/test_predictions/deberta_test_predictions_kaggle.ipynb` writes the latest DeBERTa's probabilities for
the local test rows (about 7 minutes on a T4; inputs: the bundle, the training notebook's output and the
competition data). Download `test_predictions/deberta__siamese_len512__seed43__test.npz` into
`results/deberta_pairwise/predictions/`. It computes no score: the final blend is scored once, locally, with
`scripts/run_local_test.py --name final_blend`. (A first version also tried to score on Kaggle; that step
failed before writing any result, so the test was scored only once, locally.)

LoRA fine-tune notebook: [kaggle/lora/](lora/README.md) · Kaggle: https://www.kaggle.com/code/avanigajjar/notebook56da1ff21f
