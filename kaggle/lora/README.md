# Running the LoRA fine-tune on Kaggle GPUs

This notebook runs `scripts/finetune_lora.py` (QLoRA fine-tuning of `Qwen/Qwen2.5-1.5B`) on Kaggle's free **GPU T4 x2**.

- Notebook file: `finetune_lora_kaggle.ipynb`
- Kaggle link: https://www.kaggle.com/code/avanigajjar/notebook56da1ff21f
- Author: Avani Gajjar

## What the notebook does

1. **Setup cell**
   - Finds `scripts/finetune_lora.py` inside the attached dataset (`/kaggle/input/datasets/avanigajjar/comp6721-project/...`).
   - Copies the project to `/kaggle/working/project` and moves into it.
   - Lists `data/splits` (`manifest.json`, `split_ids.csv`) to confirm the team's split files are present.
   - Runs `nvidia-smi` to confirm the GPUs (2 x Tesla T4).
2. **Install cell**
   - Installs `transformers`, `peft`, `accelerate`, `bitsandbytes` and `sentencepiece`.
   - Pip may print dependency-conflict warnings (`litellm`, `datasets`, `gradio` vs `huggingface-hub` / `pillow`). They are warnings only and do not affect training.
3. **Training cell**
   - Runs `scripts/finetune_lora.py` with base model `Qwen/Qwen2.5-1.5B`, variant `qlora`, bf16 precision, on CUDA.
   - Trains on 3,462 rows (10% of the train groups) and validates on 11,496 rows.
   - Trainable parameters: 18,469,376 of 1,562,188,288 (about 1.18%).
   - Logs the training loss every 160 batches.

## Result (1 epoch)

| Metric | Value |
|---|---|
| Validation log loss | 1.0658 |
| Validation accuracy | 0.4310 |
| Training loss | 2.64 (first log) to about 1.05-1.10 (end of epoch) |
| Runtime | about 5h 54m on GPU T4 x2 |

Note: this run used 10% of the training data and a single epoch, so the numbers are a baseline and not a final result. The local test partition is never used.

## How to run

1. On Kaggle, go to **Datasets -> New Dataset**, upload this repository (code, `scripts/`, `data/splits`), name it `comp6721-project` and keep it **Private**.
2. Go to **Code -> New Notebook -> File -> Import Notebook** and choose `kaggle/lora/finetune_lora_kaggle.ipynb`.
3. In the notebook sidebar, use **Add Input** to add the `comp6721-project` dataset.
4. Open **Settings** and set **Accelerator** to **GPU T4 x2**, and turn **Internet** on (needed for `pip install` and the model download).
5. Click **Save Version -> Save & Run All (Commit)**. The run continues in the background, so the browser can be closed.
6. When it finishes, download the output from the version's **Output** tab.

## Output

- Metrics are written to `results/metric/` inside the notebook's working project folder.
- Download them from the version's **Output** tab, or with the Kaggle CLI:

  ```bash
  kaggle kernels output avanigajjar/notebook56da1ff21f -p ./kaggle_output
  ```

- Copy the files from `results/metric/` into the repository's `results/` folder (for example `results/metric/qwen2.5-1.5b_qlora_epoch1/`).
- Do not commit large model files (adapter weights, checkpoints) unless the team agrees. Check `.gitignore` first.

## Notes

- The Hugging Face warning "unauthenticated requests to the HF Hub" is harmless. Set an `HF_TOKEN` Kaggle secret only if downloads are slow or rate limited.
- The notebook must be set to **Public**, or shared with teammates, for others to open the Kaggle link. The `comp6721-project` dataset must be shared too, or it will not run for them.
- Never paste API keys or tokens into the notebook before committing it to GitHub.
