# Yareta Personality Detection — Results and Findings

**Interim report · 3 December 2026 · Longformer v2 results now included**

## Decision

**No model is ready for production in its current form.** The shared 100-essay results are mixed, and exact five-trait accuracy is only 4–9%. The fine-tuned Longformer is a promising direction for further development: it gives us more control to improve training and data handling, and it can process long essays. That is a research path, not yet a production recommendation; it will need stronger results on a larger, untouched test set and careful review of privacy and validity risks.

## Results on the same 100 test essays

Every row below is evaluated on the same 100 essays. Accuracy and F1 values follow **EXT / NEU / AGR / CON / OPN**. The summary columns show mean F1 / mean macro-F1 / mean balanced accuracy / exact-match accuracy / Hamming loss.

| Approach | Essays | Accuracy per trait | F1 per trait | Summary metrics | Cost per 1,000 essays |
|---|---:|---|---|---|---|
| TF-IDF baseline | 100 | .530 / .490 / .550 / .580 / .560 | .685 / .474 / .710 / .696 / .681 | .649 / .444 / .529 / .040 / .458 | Local CPU; no metered charge |
| Longformer v1 | 100 | .590 / .480 / .660 / .560 / .660 | .637 / .500 / .696 / .569 / .638 | .608 / .587 / .589 / .050 / .410 | 142 s T4 time; about $0.014 at an illustrative $0.35/GPU-hour |
| Longformer v2, window-capable | 100 | .560 / .530 / .660 / .490 / .630 | .488 / .584 / .622 / .557 / .584 | .567 / .567 / .578 / .090 / .426 | 150 s T4 time; about $0.015 at an illustrative $0.35/GPU-hour |
| Gemini 3.5 Flash-Lite, prompt v1 | 100 | .610 / .540 / .650 / .520 / .630 | .688 / .685 / .711 / .273 / .713 | .614 / .538 / .585 / .040 / .410 | About $0.405 paid-list-price equivalent; incomplete usage |
| Gemini 3.5 Flash-Lite, prompt v2 | 100 | .600 / .540 / .680 / .550 / .590 | .697 / .685 / .742 / .286 / .677 | .617 / .534 / .586 / .080 / .408 | About $0.474 paid-list-price equivalent; incomplete usage |

**How to read the summary metrics** (all range from 0 to 1; higher is better except Hamming loss):
- **Mean F1** averages F1 for the positive (`y`) label across the five traits. It balances finding positive examples against avoiding false alarms.
- **Mean macro-F1** averages performance on both `y` and `n`, giving each class equal weight. It helps reveal when a model mostly predicts one answer.
- **Mean balanced accuracy** averages the model’s success at finding both `y` and `n`. It is useful when the two answers are not equally common.
- **Exact-match accuracy** is the share of essays where all five trait answers are correct at once; this is a strict, whole-essay measure.
- **Hamming loss** is the share of individual trait answers that are wrong across the evaluation set. Lower is better.

Training took about 0.94 T4 GPU-hours for Longformer v1 and 1.60 hours for v2. At an illustrative $0.35/hour, that is about **$0.33 and $0.56 upfront**; Colab’s free-tier use was not metered. Gemini costs are paid-list-price estimates, not confirmed charges, and may be low because some failed requests had no token counts.

Gemini prompt v1 gave identical answers on both passes for all 100 essays (**100% agreement**). Prompt v2 has only one completed pass, so its repeatability is not yet known.

On the original **370-essay** test evaluation (not directly comparable with Gemini’s 100), baseline mean F1/accuracy/Hamming loss were **.668/.563/.437**; Longformer v1 was **.609/.584/.416**.

On the shared 100, no model wins on every measure. Longformer v2 has the highest exact-match score (.09, compared with .05 for v1), but its mean F1 fell from .608 to .567 and Hamming loss rose from .410 to .426. It improves NEU, while reducing F1 for most other traits. Its 95% resampling intervals are broad: .508–.619 for mean F1 and .04–.15 for exact match. These results are not proof that one version is better.

## Methods and decisions

**Data and split.** The 2,467 source essays were read using the file’s cp1252 encoding and otherwise left unchanged. Checks found no blank fields, repeated essays, or unexpected labels. A fixed seed and multilabel-aware split produced 1,727 training, 370 validation, and 370 test essays. Each trait was close to evenly split between `y` and `n` (about 50–53% `y`), helping ensure that high scores could not be explained by a heavily dominant class. Essays were split before model processing; IDs were used only to keep comparisons aligned.

**Baseline.** The baseline represents words and adjacent word pairs by how informative they are, then uses five simple logistic classifiers. Validation comparisons selected the word-only, strongly regularized version; adding character fragments did not help. Weaker regularization nearly memorized the training essays but scored worse on validation, so it was rejected.

**Fine-tuning.** We chose Longformer because it can read much longer essays than common compact models, and it could be trained on a free Colab GPU. It learned five traits at once. V1 used three training passes and a standard decision threshold. Its training loss kept falling, but validation F1 almost stopped improving after pass two (.599 to .600), so simply training longer was unlikely to help.

V2 used a smaller learning step, up to five passes, overlapping text windows, and thresholds chosen using validation data. Validation F1 improved slightly over v1 (.600 to .607). However, on the shared test essays, v2’s average F1 was lower (.567 vs .608), while exact match improved from .05 to .09. This mixed result does not support a clear overall improvement. Because several settings changed together, we cannot tell which change helped or hurt.

**Long essays.** The longest essay was about 12,850 characters; the longest model input was 3,919 tokens. All essays fit within Longformer’s 4,096-token limit, so none was truncated. V2’s overlapping windows are in place for longer future essays, but no essay in this evaluation needed them. Gemini has a much larger input limit and rejects an over-limit essay rather than silently cutting it off.

**Prompted LLM.** Gemini read each essay with a written guide to the five dataset labels and returned five `y`/`n` answers. The second prompt added clearer examples of what evidence to look for and asked it to weigh both sides. Average F1 changed only slightly (.614 to .617); the two-class macro-F1 decreased (.538 to .534), conscientiousness remained weak, and openness fell. The prompt change therefore did not show a dependable improvement.

**Metrics and error patterns.** Accuracy and positive-class F1 are required; we also report measures that show whether the model recognizes both `y` and `n`, plus the fraction of essays with all five labels correct. These matter: on the shared 100, the baseline called every AGR essay `y`; Gemini called 96% of NEU essays `y`, but only 13–16% of CON essays `y`. Positive F1 alone would hide these one-sided errors.

## Limits, unsuccessful attempts, and next steps

The dataset is small and comes from one student-essay source, so results may not generalize to other people or writing. The shared 100 essays give uncertain estimates and were inspected while improving the Gemini prompt, so comparisons are **exploratory**. Gemini prompt v2 has only one run. Gemini 3.8/3.6 pilots were unavailable and produced no scores.

**Four more weeks:** Build on Longformer as the leading development candidate, while keeping the production decision open. First, review labels and data quality, and reserve new essays for a final test. Then try controlled fine-tuning and data-preparation changes one at a time, repeating across seeds to see which gains are reliable. If data rights allow, compare Gemini prompts on validation essays as a secondary option. Finish by testing the selected approach on untouched data and reviewing errors, privacy, and validity. If Longformer shows a reliable improvement, it could become the basis for a production candidate; otherwise, keep it in research and do not deploy any model yet.

**AI tools disclosure:** Copilot in VS Code helped review the implementation and interpret results. Python, model-training libraries, and Gemini were used in the experiments.