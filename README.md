# Detecting Misinformation in News Articles

A fake-news classifier trained on the WELFake dataset, with a demo you can paste an article into.

**Live demo:** https://second-read-youssef-moharm.vercel.app

The demo ("Second Read") runs a TF-IDF + style-feature model entirely in the browser, so nothing you paste is sent
anywhere. It shows the probability, the words that pushed the score each way, and how eight writing habits
(all-caps words, exclamation marks, loaded vocabulary and so on) contributed. The repo also contains the
RoBERTa baseline and the RoBERTa + style-feature "gated fusion" hybrid from the original course project, with a
notebook to train them on a free GPU.

Started as the final project for AIE241 (Natural Language Processing) at Alamein International University.

## Results

All numbers are on the same 7,965 held-out test articles. They come from `results/*.json`, which the training
scripts write; nothing in this table is typed in by hand.

| Model | Accuracy | Macro F1 | Fake recall | Real recall | Where it runs |
|---|---|---|---|---|---|
| Style features only (8 numbers, logistic regression) | 0.810 | – | – | – | – |
| TF-IDF 1-2 grams + style features, logistic regression | 0.959 | 0.955 | 0.941 | 0.969 | browser, ~1 ms |
| RoBERTa-base, fine-tuned 2 epochs | **0.9986** | **0.9985** | 0.9964 | 0.9998 | GPU / CPU server |
| RoBERTa + style features, gated fusion | **0.9986** | **0.9985** | 0.9968 | 0.9996 | GPU / CPU server |

Confusion matrices (rows = truth, columns = prediction):

| | TF-IDF: real | TF-IDF: fake | RoBERTa: real | RoBERTa: fake | Hybrid: real | Hybrid: fake |
|---|---|---|---|---|---|---|
| real | 5,027 | 161 | 5,187 | 1 | 5,186 | 2 |
| fake | 165 | 2,612 | 10 | 2,767 | 9 | 2,768 |

### Reading these results

- **The hybrid adds nothing measurable on this data.** Both transformers make 11 mistakes out of 7,965 and
  disagree on only 8 articles. The gate sends about 62% of the weight to the RoBERTa side on average, so
  the model does use the style features, but RoBERTa alone already gets almost everything right. The
  course report's hypothesis was that style features would help; on cleaned WELFake they don't.
- **99.9% does not mean fake news is solved.** Even after the dateline and duplicate cleaning above, the
  real and fake halves of WELFake come from different outlets with very different house styles, and a
  transformer picks that up almost perfectly. Expect much lower accuracy on articles from other sources
  or years. That is also why the in-browser demo, which is weaker but fully explainable, is the public one.
- Both transformers were trained for 2 epochs at 256 tokens on a free Colab T4 (about 19 minutes each),
  using [`notebooks/train_on_gpu.ipynb`](notebooks/train_on_gpu.ipynb). The saved notebook still has the
  training log in its outputs. Metrics are in `results/baseline.json` and `results/hybrid.json`.

To reproduce, open the notebook on
[Colab](https://colab.research.google.com/github/youssefmoharm/Detecting-Misinformation-in-News-Articles/blob/main/notebooks/train_on_gpu.ipynb)
or [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/youssefmoharm/Detecting-Misinformation-in-News-Articles/blob/main/notebooks/train_on_gpu.ipynb),
pick a T4 GPU and run all cells. With `HF_TOKEN` and `HF_USER` set as notebook secrets it also publishes both
models and a Hugging Face Space that serves the hybrid behind the same front end.

### About the numbers in the course report

`docs/report.tex` quotes 0.9733 for the RoBERTa baseline. That run used a random 5,000-article sample with no
de-duplication, its weights and test split were not saved, and the hybrid run never finished. Those figures
can't be reproduced. The table above replaces them: trained on the full cleaned training split, RoBERTa
reaches 0.9986, and the hybrid matches it rather than beating it.

## What the data cleaning does and why

WELFake merges four older datasets (Kaggle, McIntire, Reuters, BuzzFeed Political). Taken as-is, it lets a
model score well for the wrong reasons:

- **Wire datelines.** Almost every real Reuters article starts with `WASHINGTON (Reuters) -`. A model that
  only learns "contains Reuters" gets most of the way there. Datelines and outlet suffixes in titles
  (`- The New York Times`, `- Breitbart`) are stripped.
- **Scraping leftovers.** Lines like `Featured image via Getty Images` appear in only some sources. They are
  removed.
- **Duplicates.** Thousands of articles appear more than once, sometimes with both labels. Exact duplicates
  are dropped and conflicting ones removed *before* splitting, so no test article was seen in training.
- **Empty bodies.** Articles with fewer than 20 words are dropped.

This takes the dataset from 72,134 rows to 53,097, split 70/15/15 with a fixed seed. One more thing worth
knowing: the Kaggle page says `0 = fake`, but the data itself uses **1 = fake** (check any row with an all-caps
headline). The code follows the data.

Even after cleaning, the model still picks up on outlet habits. For example, "said on Tuesday" is a strong real
signal because wire copy is written that way. That is useful for this dataset and also the main reason not to
trust it on writing from other places and years.

## How the models work

**TF-IDF + style (the demo model).** Every one- and two-word phrase is weighted by TF-IDF (30,000 phrases,
sublinear term frequency). The eight style features are standardised and appended. A logistic regression
(C = 16, picked on the validation set) is trained on the result. Because the model is linear, each phrase's
contribution to the score is just `tfidf × weight`, which is what the demo shows. The weights are exported to
`web/model/model.json` (900 KB, 320 KB gzipped) and `web/js/model.js` reproduces the scoring in JavaScript.
A test runs both implementations on the same inputs and checks they agree to 1e-9.

**RoBERTa baseline.** `roberta-base` with a linear head on the `<s>` token, fine-tuned end to end.

**Gated fusion hybrid.** The RoBERTa `<s>` vector and the eight style features are each projected to 256
dimensions, then mixed by a learned gate:

```
s = proj_text(h_cls)          l = proj_style(features)
g = sigmoid(W [s; l])         z = g * s + (1 - g) * l       ->  MLP  ->  real / fake
```

The gate is per article and per dimension, so the model can lean on style for some articles and on wording for
others. The Space reports the average gate value and uses gradient × input to attribute the score to words.

**The eight style features** (`src/misinfo/features.py`): share of loaded words from a 116-word list,
exclamation marks per character, question marks per character, share of all-caps words, average word length,
type-token ratio, average sentence length, and log character count.

## Repository layout

```
src/misinfo/
  data.py          load, clean, de-duplicate and split WELFake
  features.py      the eight style features
  classical.py     TF-IDF + style model, explanations, JSON export
  hybrid.py        RoBERTa baseline, gated fusion model, Predictor for inference
  metrics.py       accuracy / macro F1 / per-class scores / confusion matrix
scripts/
  download_data.py      fetch WELFake (Kaggle, with a checksummed mirror as fallback)
  train_classical.py    train + evaluate the CPU model, export it for the web demo
  train_transformers.py fine-tune RoBERTa baseline and hybrid (GPU)
  deploy_space.py       push models and the demo Space to Hugging Face
web/               the demo: static HTML/CSS/JS, hosted on Vercel (project root: web/)
space/             FastAPI app + Dockerfile for the Hugging Face Space (serves web/ plus /api/analyze)
notebooks/         one-click GPU training notebook
results/           metrics written by the training scripts
tests/             pytest suite, including the Python/JavaScript parity test
legacy/            the original five step scripts from the course submission, kept for reference
docs/report.tex    the course report
```

## Running it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_data.py        # ~245 MB CSV into data/
python scripts/train_classical.py      # 5-8 min on a laptop; writes results/ and web/model/

python -m http.server -d web 8000      # open http://localhost:8000
```

Tests:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-dev.txt
pytest -q
```

The transformer tests use a tiny randomly initialised RoBERTa, so they run on CPU in a few seconds with no
downloads. The parity test needs Node.js on the path and is skipped otherwise.

To serve the transformer model yourself after training:

```bash
pip install -r space/requirements.txt
cp -r src web space/ && MODEL_REPO=models/hybrid uvicorn app:app --app-dir space --port 7860
```

## Limitations

- It classifies writing style, not truth. A carefully written false story will pass.
- The training data is 2016-2017 US political news. Expect worse results on other topics, other countries and
  recent articles.
- "Fake" here means "came from a site the dataset authors labelled unreliable". Some of those sites publish
  true stories, and some reliable outlets publish errors.
- The RoBERTa models only read the first 256 tokens (roughly the first 190 words).

## Team

Youssef Moharm (data cleaning, feature engineering), Youssef Ghait (baseline and hybrid models, training),
Kerolos Nader (analysis and error analysis). AIE241, Alamein International University.

Dataset: P. K. Verma et al., "WELFake: Word Embedding Over Linguistic Features for Fake News Detection",
IEEE Transactions on Computational Social Systems, 2021.

## Licence

The code is under the [MIT licence](LICENSE), copyright Youssef Moharm, Youssef Ghait and Kerolos Nader. It does
not cover third-party material: the WELFake dataset and the news articles quoted from it in
`web/model/examples.json` stay under their own terms.
