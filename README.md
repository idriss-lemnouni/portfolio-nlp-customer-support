# NLP Customer Support Intelligence

## Project overview

Route English banking requests with a fast sparse-text model and a validation-set abstention rule.

## Business problem and objectives

An intent router should retain routine automation and refer low-margin requests to a human queue. The evaluation defines a simple reference, a fixed protocol and output a reader can inspect and reproduce.

## Dataset

PolyAI Banking77 English queries across 77 intents, using upstream training and official test files.

## Data source and license

Banking77 is CC BY 4.0. Attribute the authors, identify the deduplication and preserve the license reference. Released reports contain aggregate intent diagnostics.

- [PolyAI Banking77 data and CC BY 4.0 license](https://github.com/PolyAI-LDN/task-specific-datasets)
- [Casanueva et al. (2020)](https://arxiv.org/abs/2003.04807)

## Architecture and technologies

Verified data snapshot → prepared observations → baseline and evaluation → aggregate outputs → offline interactive dashboard.

Python, scikit-learn, Machine Learning, NLP, Jupyter, JavaScript. The input URLs and content hashes are in [the source manifest](data/source-manifest.json). The [analysis notebook](notebooks/analysis.ipynb) independently reopens the verified inputs and displays the measured results.

## Exploratory analysis, models and evaluation

Remove normalized duplicates and cross-partition overlaps. Fit majority, word TF-IDF SVM and combined word/character TF-IDF SVM. Choose the vocabulary configuration and top-two score margin threshold on validation. Score the untouched retained official test queries.

## Results

The combined model achieved macro-F1 0.903 on 3,072 examples. Its abstention rule routed 85.4% of the holdout with 96.4% routed accuracy. Support-level plots locate intents for targeted error review.

Detailed values are stored in [metrics.json](reports/metrics.json).

## Visualizations

![Common misroutes](reports/figures/common-misroutes.png)

![Intent f1 distribution](reports/figures/intent-f1-distribution.png)

![Margin by correctness](reports/figures/margin-by-correctness.png)

![Model comparison](reports/figures/model-comparison.png)

![Query length errors](reports/figures/query-length-errors.png)

![Selective routing](reports/figures/selective-routing.png)

## Installation and reproducibility

Use Python 3.13 in a virtual environment and run the following commands from the project root. The first run downloads the pinned data over HTTPS and verifies SHA-256. Subsequent runs reuse verified files from `data/raw/`.

```powershell
python -m venv .venv
. .venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
python study.py
python -m pytest -q
python project_dashboard.py
python -c "import nbformat; from nbclient import NotebookClient; NotebookClient(nbformat.read('notebooks/analysis.ipynb', as_version=4), kernel_name='python3', timeout=180).execute()"
```

## Application demo

Open [the dashboard](dashboard.html) in a browser. Use the metric and available group controls to inspect evaluation results, expand the table for individual aggregates and download the selection as CSV.

![Dashboard in Microsoft Edge](reports/figures/dashboard.png)

## Limitations

Margins are model scores. Calibration, multilingual traffic, seasonal intents and emerging requests need separate evaluation.

## Future improvements

Test a multilingual model and report intent-specific coverage with out-of-scope requests.
