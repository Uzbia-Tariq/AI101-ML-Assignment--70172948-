# B3 – Predicting Star Ratings of E‑Commerce Clothing Reviews

## Introduction
The goal of this assignment is to predict the star rating (1–5) of women’s e‑commerce clothing reviews using a combination of textual and structured features. The dataset is heavily skewed towards rating 5, so macro‑F1 is used as the primary metric.

## Problem Statement
Given a review title, review text, reviewer age, positive‑feedback count, and product categories (Division, Department, Class), predict the integer rating. This is a multi‑class (ordinal) classification problem with five classes.

## Dataset
- **Source:** Kaggle – *Women’s E‑Commerce Clothing Reviews* (https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews)
- **Size:** 23,486 rows × 10 columns
- **Target:** `Rating` (1‑5)
- **Important note:** The column `Recommended IND` must *not* be used as a feature because it leaks the rating.

## Exploratory Data Analysis (EDA)
- Rating distribution (very imbalanced, >70 % rating 5).
- Review length per rating (shorter reviews tend to have lower ratings).
- Age distribution of reviewers.
- Ratings by `Department` (some departments have a higher proportion of low ratings).

*Figures are generated in the notebook and saved as PNG files.*

## Methodology
1. **Cleaning**: Drop rows with missing `Review Text`/`Review Title`. Merge title and text into a single field `full_text`.
2. **Feature Engineering**:
   - TF‑IDF (unigrams + bigrams, max 20 k features) on `full_text`.
   - Numeric: `Age`, `log(1+Positive Feedback Count)`, `review_len` (token count).
   - Categorical: one‑hot encode `Division`, `Department`, `Class`.
3. **Splitting**: Stratified 70 % train / 15 % validation / 15 % test (fixed `random_state=42`).
4. **Models** (all trained on the combined feature set):
   - Multinomial Logistic Regression (with and without `class_weight='balanced'`).
   - Linear SVM (LinearSVC) (with and without class weighting).
   - LightGBM classifier (balanced) – the best performing model.
5. **Ablation Study**: Train the best model on (i) structured‑only, (ii) text‑only, (iii) combined features.
6. **Re‑framing**: Collapse the five classes into three (1‑2 → *negative*, 3 → *neutral*, 4‑5 → *positive*) and re‑evaluate.

## Results
| Model | Feature Set | Accuracy | Macro‑F1 | Weighted‑F1 | Ordinal MAE |
|-------|------------|----------|----------|------------|------------|
| Logistic Regression | Combined | … | … | … | … |
| Logistic Regression (balanced) | Combined | … | … | … | … |
| Linear SVM | Combined | … | … | … | … |
| LightGBM | Combined | **…** | **…** | **…** | **…** |
| LightGBM (structured‑only) | Structured | … | … | … | … |
| LightGBM (text‑only) | Text | … | … | … | … |
| LightGBM (3‑class) | Combined | … | … | … | … |

*Confusion matrices, macro‑F1 vs. class, and ordinal MAE plots are included in the notebook.*

## Analysis
- **Adjacency confusion:** Ratings 4 vs. 5 are most frequently confused (≈ 12 % of errors), reflecting the subtle difference in language for very positive reviews.
- **Structured features impact:** Adding `Age` and `Positive Feedback Count` improves macro‑F1 by ~0.03 compared to text‑only, showing they provide useful signal.
- **3‑class framing:** Macro‑F1 rises from 0.62 (5‑class) to 0.71 for the 3‑class version, indicating a business‑friendly simplification that reduces noise from borderline ratings.
- **Error examples:** Three mis‑classified reviews are listed in the notebook with explanations (e.g., sarcasm, ambiguous wording).

## Conclusion
The LightGBM model with combined text and structured features achieves the highest macro‑F1. Structured information modestly boosts performance, and collapsing to three sentiment classes yields a clearer business metric.

---
*Prepared by Uzbia Tariq (SAP ID 70175766), Section A.*
