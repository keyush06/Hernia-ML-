# Hernia ML: Surgical Operative Note Annotation & Incisional Hernia Prediction

An end-to-end pipeline that (1) extracts structured wound closure annotations from surgical operative notes using LLMs, and (2) uses those annotations — combined with clinical tabular data and note embeddings — to predict **incisional hernia** via machine learning.

---

## Overview

Surgical operative notes contain rich, unstructured information about wound closure techniques. This pipeline uses GPT-based models via LangChain to extract standardized annotations across multiple surgical specialties, enabling downstream analysis and research.

### Supported Specialties
- Colorectal Surgery (CRS)
- Vascular Surgery
- Transplant Surgery
- Urology
- OB/GYN
- Hepatopancreaticobiliary (HPB)
- Appendectomy
- Endocrine Surgery
- Esophagus / Stomach

### Extracted Fields (examples)
- Surgical approach (open, laparoscopic, robotic, hybrid, etc.)
- Incision type and extension
- Ostomy classification
- Fascial, subcutaneous, and skin closure suture type, size, and pattern
- Port site closure details (fascia, subcutaneous, skin)

---

## Repository Structure

```
.
├── Process_OpNotes_Prompt.py   # LLM annotation pipeline (prompts redacted)
├── ml.ipynb                     # ML model for incisional hernia prediction
├── config.yaml                  # Configuration file (paths, models, experiment settings)
└── README.md
```

---

## Note on Prompts

The full prompt contents used in this pipeline are **not included** in this repository due to a confidentiality agreement and the sensitive nature of the clinical annotation task (PHI considerations).

The prompt variable names and structure are preserved in `Process_OpNotes_Prompt.py` with `""  # [REDACTED]` placeholders. If you are interested in collaboration or have questions about the methodology, please reach out directly.

---

## Setup

### Requirements

```bash
pip install openai langchain python-dotenv pyyaml pandas tqdm
```

### Environment

Create a `.env` file with your OpenAI API key:

```
OPENAI_API_KEY=your_key_here
```

### Configuration

Update `config.yaml` with your local input/output paths for each specialty and dataset type. The structure is:

```yaml
specialty:
  <specialty_name>:
    datasets:
      <manual_redacted | auto_redacted>:
        gtts:
          input: "/path/to/input/txt/files"
          output: "/path/to/output/directory"
```

---

## Usage

```bash
python Process_OpNotes_Prompt.py
```

Key parameters to configure at the top of the script:

```python
specialty_key = "esophagus-stomach-manual"  # choose specialty
dataset_key   = "manual_redacted"           # or "auto_redacted"
subset_key    = "gtts"
```

Output is one `.json` file per operative note, saved to the configured output directory.

---

## Output Format

Each JSON file contains structured annotation fields such as:

```json
{
  "pid": "12345",
  "surgical_approach": "Laparoscopic only",
  "incision_type": "",
  "closed": "No",
  "fascia_1_suture_size": "",
  "fascia_1_suture_type": "",
  "fascia_1_suture_pattern": "",
  "port_fascia_suture_size": "0",
  "port_fascia_suture_type": "vicryl",
  ...
}
```

---

---

## Machine Learning: Incisional Hernia Prediction (`ml.ipynb`)

Once structured annotations are extracted from operative notes, they are combined with patient-level clinical data and clinical note embeddings to train ML models predicting **postoperative incisional hernia**.

### Data Sources

| Source | Description |
|---|---|
| Patient-level tabular data | ~131,000 patients, 621 clinical features (demographics, comorbidities, procedure info) |
| Clinical note embeddings | 1,536-dim embeddings per patient operative note |
| LLM-extracted annotations | Structured wound closure fields from this pipeline |

### Preprocessing

- **Numerical features**: median imputation → StandardScaler → PCA (retaining 95% variance)
- **Categorical features**: mode imputation → OneHotEncoder → TruncatedSVD (50 components)
- **Embeddings**: NaN-filled with 0, StandardScaler normalized
- Final fused feature matrix combines all three modalities (~1,600+ features reduced to ~1,600 via dimensionality reduction of tabular data)

### Modeling Approach

The primary model is an **elastic-net logistic regression** (L1+L2 regularization, `class_weight="balanced"`) trained on the fused feature set. Given the class imbalance (~4:1 negative to positive), the decision threshold is tuned to maximize recall for the positive (hernia) class rather than using the default 0.5 cutoff.

**Research directions under investigation:**
- Decision tree-based models (e.g., gradient boosting, random forests) for interpretability
- Deep learning models for learning richer representations from fused tabular + embedding inputs
- AutoML approaches to systematically compare model families

### Results (Elastic-Net Logistic Regression)

| Metric | Value |
|---|---|
| Test ROC-AUC | **0.824** |
| Test PR-AUC | **0.707** |
| Recall (hernia class, tuned threshold) | **0.805** |
| Precision (hernia class, tuned threshold) | 0.404 |

The threshold is set to achieve ~80% recall on the hernia class, prioritizing sensitivity (catching true hernia cases) over precision.

---

## Citation / Contact

If you use or build on this work, please reach out. This pipeline is part of ongoing research in computational surgery and clinical NLP.
