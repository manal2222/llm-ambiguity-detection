# Large Language Models for Ambiguity Detection in Software Requirements: An Empirical Study

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25620739.svg)](https://doi.org/10.5281/zenodo.25620739)

Replication package for the paper.

| Folder | Content |
|---|---|
| `data/` | Scripts that build the requirement-level datasets and splits; split IDs in `data/splits/`; dataset sizes in `data/dataset_sizes.md` |
| `experiments/` | Notebooks used to query the models (5 LLMs x 5 prompting strategies) |
| `results/` | Model predictions and explanations for the 629 test requirements |
| `analysis/` | Scripts for RQ1-RQ3 and their outputs (`analysis/output/`) |
| `qualitative/` | Notebooks and outputs of the qualitative error analysis (RQ3); `qualitative/additional_llm_assignment/` holds an additional LLM-based category assignment that is not reported in the paper |
| `prompts/` | Prompt templates of the five prompting strategies and of the qualitative analysis |
| `models.md` | Model identifiers, revisions, and inference settings |

## Reproduce the results

```
pip install pandas openpyxl numpy scikit-learn
cd analysis
python3 rq1_individual.py
python3 rq2_ensembles.py
python3 rq3_errors.py
python3 rq3_overlap_figures.py   # Figures 3 and 4
python3 rq3_categories.py
python3 rq3_llm_assignment_additional.py   # additional analysis, not reported in the paper
```

## Rebuild the datasets

Download the original datasets into `data/raw/`:

| File | Dataset | Source |
|---|---|---|
| `CA.xlsx`, `PAA.xlsx` | CA, PAA | Ezzini et al. (2021) |
| `training.xlsx`, `test.xlsx` | ReqEval 2.0 | https://doi.org/10.5281/zenodo.4471411 |
| `DAMIR-PURE.xlsx` | DAMIR-PURE | https://doi.org/10.6084/m9.figshare.29304650 |
| `QuRE.csv` | QuRE | https://doi.org/10.5281/zenodo.16049822 |

```
pip install pandas openpyxl scikit-learn spacy==3.8.*
python3 -m spacy download en_core_web_sm
cd data
python3 prepare_ca_paa.py
python3 prepare_reqeval.py
python3 prepare_damir.py
python3 prepare_qure.py
python3 split.py
```

## Query the models

Run the notebooks in `experiments/` in Google Colab with the keys `ANTHROPIC_API_KEY`,
`OPENAI_API_KEY`, or `HF_TOKEN` as Colab secrets, and set the data and output paths in the
settings cell. The qualitative analysis notebooks in `qualitative/notebooks/` (run in order 1-3) and the additional
assignment notebook in `qualitative/additional_llm_assignment/` use `OPENAI_API_KEY`.

The original requirement texts are not included in this repository.

## License

MIT (see `LICENSE`). The license does not apply to the original datasets.


## How to cite

Paper: Alshehri, M.A.; Binkhonain, M. Large Language Models for Ambiguity Detection in Software Requirements: An Empirical Study. Submitted to *Applied Sciences* (MDPI), 2026.

Replication package: Alshehri, M.A.; Binkhonain, M. Replication Package for "Large Language Models for Ambiguity Detection in Software Requirements: An Empirical Study". Zenodo, 2026. https://doi.org/10.5281/zenodo.25620739
