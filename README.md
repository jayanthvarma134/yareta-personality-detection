# yareta-personality-detection

A personality detection model for Yareta

## Submission materials

- **Final report:** [reports/project_results_report.md](reports/project_results_report.md)
- **Video walkthrough:** [Google Drive submission folder](https://drive.google.com/drive/folders/1r4emB4sM5s_lyh76Y1m0Eoo0uzoRh3D4?usp=sharing)
- **Model artifacts:** [Google Drive submission folder](https://drive.google.com/drive/folders/1r4emB4sM5s_lyh76Y1m0Eoo0uzoRh3D4?usp=sharing)

The shared artifacts are the author's trained artifacts. Place the downloaded
`artifacts` folder in the project root to use them. If you want to train the
models yourself, you can generate your own artifacts by following the training
instructions below; outputs are saved under the root `artifacts` folder.

## Create the data splits

The split script copies the root `essays.csv` byte-for-byte into `data\essays.csv`, then creates deterministic, iterative multilabel-stratified train, validation and test CSVs. It also writes `data\split_manifest.json` with the seed, dataset hash, split IDs and label counts.

Install the requirements and run from the repository root:

```powershell
python -m pip install -r requirements.txt
python data\create_splits.py
```

The root `essays.csv` is left unchanged. Split CSVs retain all source columns, including `#AUTHID` for tracing examples; do not use that ID as a model feature.

## Shared evaluation

`src.evaluation` provides `encode_labels`, `threshold_probabilities`, and `evaluate_multilabel` for the baseline, fine-tuned model, and LLM. It reports per-trait accuracy, precision, recall, positive- and negative-class F1, specificity, balanced accuracy and macro F1, plus exact-match accuracy and Hamming loss. Pass `n_bootstrap=1000` to add reproducible essay-level 95% confidence intervals.

Evaluation requires both `true_ids` and `pred_ids`; the IDs must be unique and in exactly matching order. DataFrame label inputs are aligned to `cEXT`, `cNEU`, `cAGR`, `cCON`, `cOPN`; matrix inputs must already use that order. Convert probability outputs with `threshold_probabilities` before evaluating.

Training loss is intentionally separate from this shared metrics module. Longformer's `BCEWithLogitsLoss` is an optimization signal for the fine-tuning loop, while the shared evaluator scores predictions consistently across all three approaches.

Run the evaluation tests with:

```powershell
python -m unittest discover -s tests -v
```

## TF-IDF baseline

The baseline builds word unigram/bigram TF-IDF features, optionally combined
with character n-grams, and trains one-vs-rest logistic-regression classifiers.
It fits only on `train.csv`, selects feature and regularization settings by
mean per-trait F1 on `validation.csv`, and reserves `test.csv` for final
evaluation.

Run the commands from the repository root:

```powershell
python -m src.baseline train
python -m src.baseline test --bootstrap-samples 1000
python -m src.baseline run_infer --input path\to\essays.csv
```

For a subset comparison, add `--ids-file path\to\selected_ids.csv` to the
`test` command. The baseline uses the exact IDs and order from that file.

Training saves the reusable model, metadata, candidate metrics, and plots under
`artifacts\baseline`. The loss and validation metric plots show the
regularization sweep (not epoch-by-epoch training). Test predictions, shared
metrics, and a JSON comparison-table row are written under `results\baseline`.
The reported baseline cost is local CPU usage with no metered cloud charge;
measured inference time per 1,000 essays is reported separately.

## Fine-tune Longformer

The Colab workflow is in `Finetune_Longformer.ipynb`; its training and
evaluation implementation is in `src/finetune_longformer.py`. It fine-tunes
`allenai/longformer-base-4096` with five independent sigmoid outputs and
essay-level `BCEWithLogitsLoss`. The first token receives global attention.
Essays that exceed 4,096 tokens are divided into overlapping windows (512-token
overlap); window logits are averaged before computing the essay-level loss or
prediction, so text is not silently discarded. The checkpoint is selected by
validation mean per-trait F1 at 0.5, then per-trait thresholds are calibrated
using validation macro-F1 across both classes. The held-out test split is
evaluated only in the final notebook section.

For Colab, select a GPU runtime and copy the project folder (including `data`,
`src`, `requirements.txt`, and `requirements-finetune.txt`) to Google Drive.
Copy the original `artifacts\longformer` checkpoint and the archived
`results\gemini\gemini-3-5-flash-lite-test100-seed42-runs2\selected_ids.csv`
into the project folder as well. The notebook uses those 100 IDs by default,
evaluates the original and new windowed checkpoints on exactly the same essays,
and writes them separately to `results\longformer\test100` and
`results\longformer-v2-windowed-calibrated\test100`.
Open the notebook, set `PROJECT_DIR` to that folder, and run the setup,
training, and test-evaluation sections in order. Colab's installed PyTorch
build is retained; the optional fine-tuning requirements install the Hugging
Face and notebook dependencies.
Keep the output directory on Drive so the checkpoint survives a Colab restart.

The notebook logs token-length/window statistics, GPU details, batch loss,
epoch-level train/validation loss and metrics. It saves the best validation
checkpoint, calibrated thresholds, training history/curves, test predictions,
shared metrics, and a comparison-table JSON row. The v2 notebook uses a
4,096-token limit, 512-token overlap, batch size 1, gradient accumulation 8,
mixed precision when supported, a `1e-5` learning rate, and up to five epochs
with early stopping. Its output folder is separate so it does not overwrite the
original checkpoint.
If the GPU smoke test runs out of memory, reduce the configured window length
(for example to 2,048) and record that change; all essay text remains covered
by overlapping windows, but more windows will be needed. The implementation
forwards one window at a time to limit peak GPU memory. Reducing gradient
accumulation changes the effective batch size but usually does not resolve a
per-window out-of-memory error.

## Gemini prompted classifier

The Gemini runner is in `src/gemini_classifier.py`. The default model is
`gemini-3.8-flash`; see Google's [model specification](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash). The versioned v2 prompt is stored in
`config/gemini_personality_prompt_v2.json`. The original Flash-Lite model can
still be selected with `--model gemini-3.5-flash-lite`. Prompt templates are
snapshotted and fingerprinted for each experiment. Install its optional
dependency set with:

```powershell
python -m pip install -r requirements-gemini.txt
```

The five class meanings are now recorded from the original
[WCPR 2013 dataset guidelines](https://github.com/daureg/wcpr13/blob/master/wcpr13_guidelines.txt)
in `config/gemini_label_semantics.json` (for example, `cEXT: y=extravert,
n=shy`). The same source describes this corpus as originally collected by
James Pennebaker, with labels derived from z-scores and converted to classes.

**Important dataset-use restriction:** the WCPR guidelines' Terms of Use say
that the database cannot be sent to another party and is licensed for
non-commercial academic research. Sending the essay text to Gemini would
disclose it to a third party. Public availability and anonymization do not
override those terms. Do not run API requests on this corpus unless you first
obtain explicit written authorization that covers the proposed processing and
the assignment's use. The runner enforces this with
`GEMINI_DATA_USE_AUTHORIZED=yes`; do not set it based only on the data being
public. A local request-plan preview does not contact Google and remains safe
to run:

```powershell
python -m src.gemini_classifier plan --split test --sample-size 100 --runs 2
```

This writes the deterministic ID list, without making API calls, to
`results\gemini\gemini-3-8-flash-test100-seed42-runs2\selected_ids.csv`.
Use this file for both local-model evaluations:

```powershell
python -m src.baseline test --ids-file results\gemini\gemini-3-5-flash-lite-test100-seed42-runs2\selected_ids.csv --results-dir results\baseline\test100
python -m src.finetune_longformer test --artifact-dir artifacts\longformer --ids-file results\gemini\gemini-3-5-flash-lite-test100-seed42-runs2\selected_ids.csv --results-dir results\longformer\test100
python -m src.finetune_longformer test --artifact-dir artifacts\longformer-v2-windowed-calibrated --ids-file results\gemini\gemini-3-5-flash-lite-test100-seed42-runs2\selected_ids.csv --results-dir results\longformer-v2-windowed-calibrated\test100
```

The Longformer CLI requires the saved GPU checkpoint and a CUDA runtime. The
notebook defaults `EVALUATION_IDS_FILE` to this archived 100-ID CSV; change it
if you want to use another saved subset. Each prediction CSV contains essay IDs
so you can verify the evaluated rows match.
The Gemini run below also accepts this same `--ids-file`, locking it to exactly
the list used by the local models.

Once written authorization is in hand, configure the verified project tier and
keep the API key in an environment/Colab secret manager, never in this
repository, a notebook, a log, or chat. Google's
[Gemini API pricing and terms](https://ai.google.dev/gemini-api/docs/pricing)
say free-tier submitted content may be used to improve products, while paid
tier content is not. For a free-tier project, explicitly acknowledge that
policy too:

```powershell
$env:GEMINI_API_TIER = "free"
$env:GEMINI_DATA_USE_AUTHORIZED = "yes"
$env:GEMINI_FREE_TIER_DATA_USE_ACCEPTED = "yes"
# Set GEMINI_API_KEY through your secret manager.
python -m src.gemini_classifier run --split test --sample-size 100 --runs 2 --ids-file results\gemini\gemini-3-8-flash-test100-seed42-runs2\selected_ids.csv
```

For a paid-tier project, use `GEMINI_API_TIER="paid"` and
`GEMINI_DATA_USE_AUTHORIZED="yes"` instead; the free-tier acknowledgment is
not needed. `gemini-3.8-flash` is the default model ID. In REST, `:generateContent`
is the method suffix in the URL, not part of that ID. The Python runner calls
`client.models.generate_content`, with JSON-schema-constrained output and
locally validated `y`/`n` labels. GenerateContent does not use the Interactions
API's `store` flag; all provider processing remains subject to Google's terms.

To run all 370 test essays, use `--sample-size all` and a distinct
`--experiment-name`. Two full passes require up to 740 generation requests.
The default local safety budgets (12 RPM, 200,000 estimated input TPM and 450
requests per Pacific day) are deliberately below the quota figures supplied
for this project; they are not read from the Google project. A local
`.project_quota.jsonl` ledger under the output root tracks this runner's calls
across experiment folders, but cannot see usage from AI Studio, other scripts,
or other computers. Use one process at a time. Check the model-specific active
limits in AI Studio and tune them explicitly. Input TPM throttling uses
Google's rough four-characters-per-token estimate; actual token usage from each
response is saved for cost reporting.

For a one-essay format pilot, first create a validation ID list locally:

```powershell
python -m src.gemini_classifier plan --split validation --sample-size 1 --runs 1 --experiment-name one-essay-pilot
```

Only after confirming authorization, run that one essay and inspect
`results\gemini\one-essay-pilot\gemini_validation_predictions.csv` for the
validated labels. The raw structured response is in `requests.jsonl`, and
metrics are in `gemini_validation_run_1_metrics.json`. One essay is a prompt
and output-format check, not a meaningful performance estimate; use
`--bootstrap-samples 0` for that pilot.

After completing the authorization and API-key setup above, run:

```powershell
python -m src.gemini_classifier run --split validation --sample-size 1 --runs 1 --bootstrap-samples 0 --ids-file results\gemini\one-essay-pilot\selected_ids.csv --experiment-name one-essay-pilot --show-predictions
```

Freeze the prompt,
model and generation settings before running the test split. Gemini 3.8 Flash
supports JSON-schema output; the runner also validates the exact
five keys and `y`/`n` values locally, records bounded retries and resumes only
successful essay/run pairs. If a process stops after a request starts but before its
outcome is saved, it stops on resume until you explicitly opt into
`--retry-unknown`, since that request might already have consumed quota.
Generation uses a fixed seed, low thinking, and a 256-token output cap, without
setting a temperature. The seed does not guarantee identical outputs, so
agreement is measured from the two actual passes.

The runner saves selected IDs, the frozen prompt contract, a manifest, an
append-only request journal, label-only predictions, per-run metrics,
run-to-run agreement, token usage, cost estimates and a Results-table row
under `results/gemini/`. It never writes essay text to its local journal. The
result row uses run 1; the second run is reported separately for repeatability.
The estimated cost uses model-specific standard paid rates. As of December
2026, the configured defaults are $0.75/1M input and $3.75/1M output tokens for
Gemini 3.8 Flash (including thought tokens), and $0.30/$2.50 for Gemini 3.5
Flash-Lite. Free-tier token usage is not billed, though the estimate is still
reported as a paid-list-price equivalent for comparison. The API input context
limit is 1,048,576 tokens; the runner uses a conservative local estimated-input
budget of 900,000 tokens and rejects oversized requests rather than truncating
them. Token estimates use Google's rough four-characters-per-token guidance,
not the model's exact tokenizer. Check current pricing and update
`--input-price-usd-per-million` and
`--output-price-usd-per-million` before running if rates have changed.
