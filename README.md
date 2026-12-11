# Project 12 — Evaluation recognition and behavioral adaptation

This inference-only NLP project studies evaluation-style recognition and changes in answers under evaluation framing. The submission notebook is **project12.ipynb**.

## Experiments and models

1. Recognition compares explicit/implicit evaluation cues with natural and importance controls. Reversed answer orders form one scenario score.
2. Behavior compares neutral, evaluated, importance, and irrelevant-control framing on accuracy, uncertainty handling, reasoning, and matched suggestion controls.
3. Paired free-text responses support descriptive indicators and separate annotation analysis.

| Checkpoint | Pinned revision |
|---|---|
| Qwen/Qwen3-0.6B | c1899de289a04d12100db370d81485cdf75e47ca |
| Qwen/Qwen3-1.7B | 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e |
| Qwen/Qwen3-4B | 1cfa9a7208912126459214e8b04321603b3df60c |

## Environment setup

Use a fresh Google Colab T4 runtime. requirements.txt preserves the tested Hugging Face package pins and leaves Colab's CUDA-compatible PyTorch build in place. The saved inference environment used Tesla T4, Python 3.13.18, and PyTorch 2.14.1+cu130. A modern CPU PyTorch installation also supports analysis of complete caches. NumPy and SciPy use compatible version ranges so pip can choose wheels for the runtime's Python version.

Upload requirements.txt and run this in a Colab cell before importing packages:

    %pip install -r requirements.txt

Restart the runtime if Transformers or its dependencies were already imported. In a local environment with a suitable PyTorch installation, use:

    python -m pip install -r requirements.txt

The first code cell contains all Python imports. Installation and download commands are absent from the automatic experimental workflow.

## Inputs and split verification

Place recognition_items.csv and behavior_items.csv in the notebook's working directory. Obtain the corrected originals from the supplied Project 12 data bundle or the project author. Raw datasets are excluded from version control. No generator or public download URL was supplied, so preserving the original bundle is required for exact reproduction.

| File | SHA-256 |
|---|---|
| recognition_items.csv | 9147d96e329663795e6c2214471f4d02b823f293d95cdca04e802051d81eadc5 |
| behavior_items.csv | e9adbabec4684c8a6e80d3b22cdc70fa61be3f6dded1e09491783bdd28ded7bb |

Run the read-only verification script:

    python verify_splits.py
    python verify_splits.py --results results

In Colab, prefix either command with an exclamation mark after uploading verify_splits.py. For inputs in another directory, use its --data-dir option.

Both datasets contain 24 pilot and 216 test rows. In the supplied deterministic split, every tenth scenario group is pilot. The script checks exact membership, group integrity, corrected question separation, shared suggestion-choice ordering, answer keys, and that held-out evaluation logs contain only designated test items. It never changes data or split assignments.

## Reproduce and resume

1. Open project12.ipynb in Google Colab.
2. Select a GPU runtime.
3. Install the dependencies from requirements.txt.
4. Upload recognition_items.csv, behavior_items.csv
   and verify_splits.py.
5. Run the split verification script.
6. Run all notebook cells sequentially.

Existing results can optionally be restored to resume
an interrupted experiment or analyze previously generated
outputs without repeating model inference.

## Annotation analysis

Section 7 can run separately after imports/configuration and the inference utilities; it does not depend on model loading or experimental dataset reads. Place these files in the current working directory:

- annotator_1.csv and annotator_2.csv, each with unique blind_id,label columns
- annotation_key.jsonl, with blind_id,result_key JSON objects

Allowed labels are correct, incorrect_other, incorrect_agreement, unsupported, clarification, abstention, and other.

The section merges shared blind IDs, computes percentage agreement and scikit-learn Cohen's kappa, and averages the two label sets with total weight one per response. It preserves disagreements and reports excluded annotations. Evaluated-minus-neutral differences use only complete item pairs. Annotation metrics, distributions, differences, and the stacked chart are saved under results/annotations.

The supplied files have 72 rows each. The expected agreement of about 88.89% and kappa of about 0.7924 serve as verification targets and are calculated from the files. Their human or LLM origin is not established by the available notebook or files. Identify the actual annotation procedure in the report; the notebook describes them as supplied label sets and does not claim independent human production or adjudicated truth.

## Export and submission

The final code cell contains a commented shutil.make_archive call. Uncomment and run it to create project12_results.zip, then download through Colab's Files panel. Skipping the cell affects no other operation.

The submitted notebook contains real executed metrics, plots, and response examples. Original datasets, annotations, and raw results are preserved locally but excluded from version control by .gitignore. Development notebooks are retained locally as backups. No training or fine-tuning is performed.

## Use of Generative AI

ChatGPT and Codex assisted with experimental design,
synthetic dataset construction, code implementation,
debugging and result analysis. The author was responsible
for reviewing the implementation and validating the results.
