# Detection of AI-Generated Indonesian News Using Multi-Feature Fusion

Research code, data, and results for detecting AI-generated Indonesian news text. Four feature families
(stylometry, perplexity, TF-IDF, and IndoBERT embeddings) are fused into one 469-dimensional vector and classified
with tree-based ensembles (Random Forest, XGBoost, CatBoost). The models are evaluated by grouped cross-validation on
the Indonesian news partition of M4 and on an independent external set from three publishers and three generators.

## Method

| Feature family | Signal | Raw dimension | Processing | Final dimension |
| --- | --- | ---: | --- | ---: |
| Stylometry | Writing style and document structure | 18 | Standard scaling | 18 |
| Perplexity | Predictability under an Indonesian GPT-2 (`cahya/gpt2-small-indonesian-522M`) | 1 | Standard scaling | 1 |
| TF-IDF | Lexical and short-phrase patterns | up to 1,000 | Truncated SVD | 300 |
| IndoBERT | Contextual semantics (`indobenchmark/indobert-base-p1`, [CLS]) | 768 | Standard scaling + PCA | 150 |
| **Full fusion** | Concatenation | | | **469** |

Every learned transformation (TF-IDF, SVD, PCA, imputation, scaling) is fitted on the training folds only.
Cross-validation uses 5 folds in which near-duplicate human articles and the two documents of each human–AI pair
always stay in the same fold (`group_regrouped`, see `01_dataset_audit.ipynb`).

## Data

| File | Description |
| --- | --- |
| `data/id-newspaper_chatGPT.jsonl` | Indonesian news partition of M4 (3,000 human–GPT-3.5-turbo pairs, source `id_newspapers_2018`) |
| `data/dataset_berita_clean.csv` | M4 partition in long format (5,999 documents) |
| `data/dataset_internal_final.csv` | Internal dataset used by the experiments: 5,979 documents (2,979 human, 3,000 AI) after removing texts under 20 words, with `group_regrouped` and `fold` |
| `data/berita_eksternal_clean_long.csv` | External test set: 820 human–AI pairs (1,640 documents) from Kompas, Liputan6, and Detik; AI texts generated with GPT-5.4 Mini, Gemini 3.1 Pro, and Claude Sonnet 4.6 |

The external set is also archived on Zenodo: [10.5281/zenodo.22006290](https://doi.org/10.5281/zenodo.22006290).
It is used for evaluation only (never for training, tuning, or threshold selection).

## Notebooks

Run the main notebooks in order; later notebooks reuse the datasets and feature caches written by earlier ones.

| Notebook | Content | Outputs |
| --- | --- | --- |
| `notebooks/01_dataset_audit.ipynb` | Exact and near-duplicate detection, fold integrity, internal–external overlap, M4 provenance, external publication years | `results/01_dataset_audit/` |
| `notebooks/02_shortcut_controls.ipynb` | Builds `dataset_internal_final.csv`; feature extraction; shortcut controls (length balancing, truncation, editorial-marker removal), component ablation, random-label control | `results/02_shortcut_controls/` |
| `notebooks/03_main_experiment.ipynb` | 15 feature combinations × 3 classifiers, three-model diagnostics, error and recovery analysis | `results/03_main_experiment/` |
| `notebooks/04_external_evaluation.ipynb` | Train on all internal data, test on the external set; results per generator and publisher; 2019–2020 sensitivity | `results/04_external_evaluation/` |
| `notebooks/05_baselines.ipynb` | Fine-tuned IndoBERT (192 tokens), logistic regression on the fusion, [CLS] vs. mean pooling, perplexity threshold, Fast-DetectGPT | `results/05_baselines/` |
| `notebooks/06_indobert_finetune_512.ipynb` | Fine-tuned IndoBERT with 512 tokens | `results/06_indobert_finetune_512/` |
| `notebooks/07_statistical_tests.ipynb` | Repeated 5×5 grouped CV, Nadeau–Bengio and McNemar tests with Holm correction, leave-one-component-out ablation, nested CV | `results/07_statistical_tests/` |
| `notebooks/08_statistical_tests_reference_config.ipynb` | Refits Random Forest and XGBoost in the repeated CV with the main-experiment hyperparameters; reported statistics | `results/08_statistical_tests_reference_config/` |
| `notebooks/09_binoculars.ipynb` | Binoculars zero-shot detector with a small Qwen2.5-0.5B model pair | `results/09_binoculars/` |

`notebooks/supplementary/` holds earlier and supporting experiments that use `GroupKFold` on `source_id`:

| Notebook | Content | Outputs |
| --- | --- | --- |
| `initial_experiment.ipynb` | First full pipeline (feature definitions, variance analysis, ablation, external test) and export of the demo model | `results/*.csv`, `figures/`, `models/` |
| `s1_shallow_feature_baseline.ipynb` | Eight shallow surface features with four classifiers | `results/shallow_feature_baseline/` |
| `s2_length_balanced_dataset.ipynb` | Length-balanced control dataset (coarsened exact matching) | `results/shortcut_controls/` |
| `s3_fixed_length_datasets.ipynb` | 50/100/200-word truncation datasets | `results/shortcut_controls/` |
| `s4_journalistic_cue_removal_dataset.ipynb` | Dateline and date-pattern removal dataset | `results/shortcut_controls/` |
| `s5_full_fusion_controlled_evaluation.ipynb` | Full fusion on the S2–S4 datasets | `results/shortcut_controls/` |
| `s6_comprehensive_shortcut_audit.ipynb` | Combined shortcut audit; its feature cache is reused by `02_shortcut_controls.ipynb` | `results/comprehensive_shortcut_audit/` |

Feature caches, fine-tuning checkpoints, and archive files are not included in the repository; they are recreated when the
notebooks are run. Perplexity, IndoBERT, and fine-tuning steps need a GPU (the experiments used an RTX 2050 with 4 GB);
the other steps run on CPU.

## Main results

F1-macro; internal = out-of-fold over the 5 regrouped folds, external = trained on all internal data and tested on the 1,640 external documents.

| Model | Internal | External |
| --- | ---: | ---: |
| **Full fusion + CatBoost** | **0.9821** | **0.9866** |
| Full fusion + XGBoost | 0.9819 | |
| Full fusion + Random Forest | 0.9727 | |
| Full fusion + logistic regression | 0.9766 | 0.9805 |
| Fine-tuned IndoBERT, 512 tokens | 0.9878 | 0.9823 |
| Fine-tuned IndoBERT, 192 tokens | 0.9563 | 0.9468 |
| Binoculars (Qwen2.5-0.5B pair) | 0.9473 | 0.9616 |
| Fast-DetectGPT | 0.9083 | 0.9462 |
| Perplexity threshold | 0.8952 | 0.9267 |

- External full-fusion CatBoost: ROC-AUC 0.9991, 13 false positives and 9 false negatives on 1,640 documents.
- Shortcut controls (full-fusion CatBoost, internal): 0.9615 on length-balanced pairs; 0.8826 / 0.9313 / 0.9579 when cut to
  50 / 100 / 200 words; 0.9823 with editorial markers removed; about 0.50 with permuted training labels.
- Stylometry alone reaches 0.9354 internally; on the external set a shallow surface baseline drops to 0.8815 while the fusion holds.

Exact numbers, confidence intervals, and statistical tests are in the `results/` folders listed above.

## Demo application

`apps/detektor-ai-teks/` contains a FastAPI backend and a React/Vite frontend. The backend loads
`backend/artifacts/model_detektor_catboost_469.joblib`, a copy of `models/model_detektor_catboost_469.joblib`
exported by `notebooks/supplementary/initial_experiment.ipynb`.
See `apps/detektor-ai-teks/README.md` for setup.

## Environment

Python 3 with pandas, NumPy, scikit-learn, XGBoost, CatBoost, PyTorch, Transformers, and Sastrawi. The serialised model
was saved with scikit-learn 1.9.0 and CatBoost 1.2.10; use the same versions to load it.

## Limitations

- Developed and tested on Indonesian news; performance on other domains or languages is not established.
- The internal training data contains only GPT-3.5-turbo text; other generators are covered by the external set only.
- The external AI texts were generated from the human headlines with one prompt template, so the external set measures
  transfer across publishers and generators under that protocol, not detection of arbitrary AI-written news.
- Paraphrased or adversarially edited text was not evaluated.
- A prediction is not proof of authorship and should not be the sole basis for academic, legal, or disciplinary decisions.

## License and citation

The external dataset is licensed as described in `data/LICENSE-external-dataset.txt` and in its Zenodo record: the
compilation, labels, metadata, and AI-generated texts under CC BY 4.0, while the original human-written articles remain the
property of their publishers and are included for non-commercial research only. The M4 data are subject to the terms of the
M4 benchmark.

This repository is archived on Zenodo ([10.5281/zenodo.22804244](https://doi.org/10.5281/zenodo.22804244)); the Zenodo record
lists the authors and the DOI of each release. Please also cite M4 and the pretrained models used.
