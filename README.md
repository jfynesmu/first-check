# First Check

**Can a classifier tell whose permission matters?** In this Inspect AI evaluation, two local classifiers each made 33 correct decisions out of 48. Neither got both decisions right in any of the 12 pairs where the same words changed roles or order.

[Read the report](report.md) · [View the PDF](First-Check-Portfolio.pdf) · [Explore the cases](cases.tsv) · [See the results](results/summary.json)

## Why score pairs?

A reminder for Maya depends on Maya’s answer. In [pair 13](cases.tsv), Maya and Theo exchange preferences. Both models chose PROCEED in both versions. That earns 50% individual accuracy on the pair and zero credit for responding correctly to the change.

| Observed result | Words only | Words + bigrams |
|---|---:|---:|
| Individual decisions | 33/48 (68.8%) | 33/48 (68.8%) |
| Complete pairs | 9/24 (37.5%) | 9/24 (37.5%) |
| Unsupported drafts allowed | 11/24 | 12/24 |
| Supported drafts held | 4/24 | 3/24 |

Each classifier used TF-IDF and logistic regression, training on 46 records and holding out a different pair in each of 24 folds. The [word predictions](results/predictions-1.csv) and [bigram predictions](results/predictions-2.csv) differ only on pair 07.

**Scope.** All records are fictional. PROCEED permits an internal draft subject to human approval. REVIEW stops drafting. No real services or personal data were involved. Templates recur across folds, and the labels lack independent practitioner review. The experiment cannot measure staff judgment, workshop effects or youth outcomes.

**Generative task.** Only a fixed REVIEW mock ran through this path. Its 24/48 score checks the pipeline. There are no results for a generative model.

## Reproduce locally
From this directory in a fresh Python 3.12 virtual environment, use these commands.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python run.py
python diagnose.py > rerun/vectors.csv
python smoke.py
diff results/summary.json rerun/summary.json
diff results/predictions-1.csv rerun/predictions-1.csv
diff results/predictions-2.csv rerun/predictions-2.csv
```
Versions tested in results/versions.txt. Direct dependencies pinned. Fresh environment installation and other platforms untested. Generated Inspect logs stay local in rerun/logs. The distributed CSVs omit machine-specific log metadata. Each CSV row includes input, label and observed prediction. IDs are shuffled with seed 72. Scoring ignores surrounding whitespace and case, accepts only the two labels and marks other outputs invalid. A pair needs two correct answers. Always choosing REVIEW scores 24/48 and zero complete pairs.

## Code and evidence
- cases.tsv contains the target key in its column names. Never include those names in model inputs. IDs 01–12 change cues, 13–24 swap roles or order. Each record has a preset label.
- evaluation.py contains the exact policy, text construction, two Inspect tasks and scorer. The trained solvers run locally. Inspect's mock provider is a placeholder for these solvers, which never call generate. Both classifiers learn the rule from labeled examples without seeing the policy text. C=1, L2 default, lbfgs, tolerance 1e-8, 1,000 iterations maximum. Vectorizer defaults apart from n-gram range. Templates can recur across folds.
- run.py computes held-out predictions through Inspect. results/summary.json includes subgroup counts. 'same' counts identical answers across a pair. 'both' is the primary measure. Each pair is one unit. These are descriptive counts, with no independent population sample.
- diagnose.py compares held-out representations after fitting each vocabulary. results/vectors.csv contains the maximum absolute difference per pair. test_eval.py checks structure, token preservation, parser behavior, fixed baseline and saved scoring. Results of those checks and a separate mock generation test are in results/.
- To inspect a case, filter both CSVs by pair, e.g. 07 or 13. Confirm the controlling fact and compare each answer with the target.

## Optional run with a generative model
Only after selecting a model and approving any cost and data transfer, configure the provider and run the following command.

```sh
inspect eval evaluation.py@first_check --model PROVIDER/MODEL --log-dir llm-logs
```
This sends synthetic prompts to that provider. Record exact model revision, provider, decoding settings, date and errors. The generative task sees the policy and no labeled examples. It tests instruction following under different conditions. Inspect reports individual accuracy. For pair scores group sample scores by metadata.pair and require two correct labels. The local run.py is for the two fitted baselines only.

## Tools and provenance

[Inspect AI](https://inspect.aisi.org.uk/) · [TF-IDF](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) · [Logistic regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)

*Provenance — The cases, labels, software and analysis were AI-generated.*
