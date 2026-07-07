# Multi-task NER + News Attribute Classification on NEREL

Pet project for a news analytics NLP pipeline. The model uses one shared Transformer encoder to solve two tasks at once:

- token-level Named Entity Recognition with BIO tags;
- document-level multi-label classification of 30 NEREL attributes.

The experiment is implemented as a single reproducible Jupyter notebook with saved outputs.

## Repository Structure

```text
.
|-- NEREL_multitask_news_analytics.ipynb
|-- README.md
`-- requirements.txt
```

## Dataset

The project uses the public Hugging Face dataset [`danasone/nerel`](https://huggingface.co/datasets/danasone/nerel).

In this run the dataset contains 746 news documents with:

- `tokens` and BIO entity tags;
- `cls_vec`, a 30-dimensional multi-hot vector;
- raw document text.

## Approach

The notebook covers the full pipeline:

1. Load and normalize NEREL.
2. Run EDA for document length, BIO tags, and class balance.
3. Align word-level BIO labels with subword tokens.
4. Build PyTorch Dataset and DataLoader objects.
5. Train a joint model with:
   - shared encoder;
   - NER token head;
   - document classification head;
   - class-weighted token loss;
   - positive-class weighted multi-label loss;
   - optional uncertainty weighting between tasks.
6. Evaluate validation/test F1 metrics.
7. Run inference on a custom sentence and inspect errors.

## Results From The Saved Run

Validation after 5 epochs:

- `token_f1_macro`: about `0.621`
- `token_f1_micro`: about `0.859`
- `cls_f1_micro`: about `0.741`
- `cls_f1_macro`: about `0.728`

Test metrics:

- `token_f1_macro`: about `0.622`
- `token_f1_micro`: about `0.866`
- `cls_f1_micro`: about `0.746`
- `cls_f1_macro`: about `0.731`

The weighted loss improves NER substantially, especially macro-F1. The document-level classifier becomes more sensitive to rare positive labels, but with a fixed `0.5` threshold its micro-F1 drops below the previous unweighted result. The next step is to tune a separate threshold for each CLS label on the validation split.

## How To Run

Create an environment and install dependencies:

```bash
pip install -r requirements.txt
```

Then open and run:

```text
NEREL_multitask_news_analytics.ipynb
```

The notebook sets Hugging Face cache inside the working directory:

```python
os.environ.setdefault("HF_HOME", str(Path(".hf_cache").resolve()))
```

This helps avoid permission issues on machines where the default user cache is not writable.

## Notes

The default model is `cointegrated/rubert-tiny2`, which is fast enough for a compact experiment. For a stronger but slower run, replace it with a larger Russian encoder, for example `DeepPavlov/rubert-base-cased`, and reduce batch size if GPU memory is limited.

The loss is weighted in two places:

- `CrossEntropyLoss(weight=...)` gives rare BIO tags a stronger signal;
- `BCEWithLogitsLoss(pos_weight=...)` gives rare document attributes a stronger signal.

This improves rare-label learning, but it also changes the precision/recall balance. For the CLS task, a fixed threshold is no longer ideal after adding `pos_weight`.

## Limitations And Next Steps

- Tune classification thresholds per CLS label instead of using a fixed `0.5`.
- Increase `max_length` to reduce truncation of long documents.
- Compare the joint model with two single-task baselines.
- Train longer or use a larger encoder for better NER quality.
