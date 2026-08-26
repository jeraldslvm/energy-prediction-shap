# Software Energy Consumption Prediction at Scale Using Gradient Boosting and SHAP Across Static and Dynamic Code Metrics

This repository contains the implementation and supporting artifacts for the paper:

Software Energy Consumption Prediction at Scale Using Gradient Boosting and SHAP Across Static and Dynamic Code Metrics

## Mission / Aim

The goal of this project is to investigate and model software energy consumption using both static and dynamic code metrics. The repository implements a full machine learning pipeline for:

- loading and cleaning project-level software metrics data
- exploring relationships between code metrics and energy consumption
- benchmarking multiple regression models
- selecting the most informative features
- interpreting model decisions with SHAP values
- generating analysis plots and summary outputs for publication

The project is designed to support research in green software engineering, performance-aware software analysis, and explainable AI for software quality and energy efficiency.

## Repository Contents

- `pipeline_Dynamic Code Metrics.py` — main analysis and modeling pipeline
- `dataset_Jerald.zip` — compressed dataset archive used by the pipeline
- `consolidated_feature_ranking.csv` — feature ranking summary
- `descriptive_statistics.csv` — descriptive statistics
- `model_comparison.csv` — model benchmark results
- `shap_feature_ranking.csv` — SHAP-based ranking
- generated figures in the project root (PNG outputs)

## Dataset

The dataset is provided as a compressed archive:

- `dataset_Jerald.zip`

The pipeline expects an SQLite database with a table named `analysis_results_clean`.

To use the dataset:

1. Extract the ZIP file in the repository root.
2. Ensure the extracted SQLite database is available locally.
3. Update the database path in `pipeline_Dynamic Code Metrics.py`:

```python
DB_PATH = '/absolute/path/to/your/extracted/database.sqlite'
TABLE = 'analysis_results_clean'
```

Note: the script currently contains a placeholder value:

```python
DB_PATH = 'path_to_dataset'
```

Replace it with the real file path before running the pipeline.

## Installation

This project is built with Python 3.10+ and includes a `requirements.txt` file for the exact dependency set used by the project.

### 1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install required dependencies from `requirements.txt`

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This is the recommended setup for the repository, since `requirements.txt` keeps the environment reproducible and avoids manually installing packages one by one.

## Running the Pipeline

From the repository root:

```bash
python "pipeline_Dynamic Code Metrics.py"
```

The script will:

- connect to the SQLite dataset
- preprocess the metrics and target variables
- compute correlations and descriptive statistics
- train and compare regression models
- generate SHAP-based explanations
- save plots and result tables in the working directory

## Expected Outputs

The script generates several outputs, including:

- correlation heatmaps
- distribution plots
- residual and prediction plots
- model comparison metrics
- feature rankings and SHAP results

## Project Notes

This repository is intended for reproducible experimentation, benchmarking, and explainability analysis in software energy estimation.

It is useful for:

- software engineering research
- sustainable computing studies
- energy-aware performance modeling
- explainable ML for software metrics analysis

## License

This project is provided for research and educational purposes. Please check the repository owner or project publication for any formal licensing or citation requirements.

## Citation

If you use this work in research, please cite the associated paper:

Software Energy Consumption Prediction at Scale Using Gradient Boosting and SHAP Across Static and Dynamic Code Metrics
