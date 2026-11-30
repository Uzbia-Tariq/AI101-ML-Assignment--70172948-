Uzbia Tariq
SAP ID: 70172948
Section: A


# AI101 ML Assignment Repository

This repository contains the implementations for the three pools of the assignment.

## 📂 Repository structure
```
AI101-ML-Assignment--70172948-/
│   README.md               # <‑‑ you are reading this file
│   requirements.txt        # Python dependencies
│
├─ A1_Breast_Cancer/        # Pool A – Task A1 (breast‑cancer classification)
│   ├─ run_a1.py           # training script
│   ├─ run_a1_results.py   # results script
│   └─ A1_Report.md        # report (generated from the notebook)
│
├─ B3_StarRatings/          # Pool B – Task B3 (e‑commerce rating prediction)
│   ├─ B3_StarRatings/b3_clothing_reviews.ipynb
│   └─ B3_StarRatings/B3_Report.md
│
├─ C3_Image_Captioning/     # Pool C – Task C3 (image captioning)
│   ├─ c3_flickr8k.ipynb
│   └─ C3_Report.md
│
└─ data/                    # **Do not commit** large data files here. See the README inside each task for download instructions.
```

## 🔧 How to run each task
### A1 – Breast‑cancer classification
```bash
cd A1_Breast_Cancer
python run_a1.py   # trains the model
python run_a1_results.py   # prints the final metrics
```
The notebook `A1_Report.md` summarises the methodology, EDA, model performance and analysis.

### B3 – Star‑rating prediction (structured + text)
```bash
cd B3_StarRatings
jupyter notebook b3_clothing_reviews.ipynb
```
Run the notebook from top to bottom – it will produce the final report (`B3_Report.md`).

### C3 – Image captioning (Flickr‑8k)
1. **Download the Flickr‑8k dataset** (see `C3_Image_Captioning/data/README.md`).
2. Extract it so that `C3_Image_Captioning/temp_extract/Images` and `captions.txt` are present.
3. Open the notebook:
```bash
cd C3_Image_Captioning
jupyter notebook c3_flickr8k.ipynb
```
The notebook trains a ResNet‑50 encoder + LSTM decoder, evaluates BLEU scores and produces the analysis in `C3_Report.md`.

## 📦 Dependencies
All required packages are listed in `requirements.txt`. Install them with:
```bash
pip install -r requirements.txt
```

---
*Prepared by **Uzbia Tariq** (SAP ID 70175766) – Section A*
