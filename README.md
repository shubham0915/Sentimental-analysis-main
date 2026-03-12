# Sentimental Analysis Project (Hotel Reviews)

A simple, local-first sentiment and sarcasm analysis workflow for hotel reviews.

This project reads hotel reviews from an Excel file, runs multiple models (VADER, RoBERTa, BERT), adds sarcasm signals, and produces merged comparison outputs in the `outputs/` folder.

---

## 1) Project Goal

The goal is to analyze customer reviews from multiple perspectives:
- **Lexicon-based sentiment** (VADER)
- **Transformer-based sentiment** (RoBERTa, BERT)
- **Rule-based sarcasm detection**
- **Final merged view** combining model outputs side-by-side

This helps compare how different models interpret the same text and gives a practical final dataset for reporting or dashboarding.

---

## 2) Input and Output Locations

### Main Input
- `hotel.xlsx` (root folder)

### Main Output Folder
- `outputs/`

All generated files are written to `outputs/`.

---

## 3) What Each File Does (Step-by-Step)

## `BERT.ipynb`
Purpose: Run multilingual BERT sentiment classification with local caching and progress logs.

Steps:
1. Set local paths and create `outputs/`.
2. Load `hotel.xlsx`.
3. Normalize review column (`Review` -> `Review Summary` if needed).
4. Clean and standardize text.
5. Optional Hugging Face token input.
6. Download/cache model files in `outputs/hf_models/`.
7. Run a first-20-row validation test.
8. Run full inference for all rows.
9. Convert BERT label output to numeric stars and binary sentiment.
10. Save final files.

Outputs:
- `outputs/hotel_reviews_cleaned_preview.xlsx`
- `outputs/hotel_reviews_bert_full_sentiment.xlsx`

Model output and conversion:
- Raw model label format: strings like `"1 star"` ... `"5 stars"`
- Extracted numeric field: `stars` (1 to 5)
- Confidence field: `sentiment_score` (model probability)
- Final binary sentiment:
  - `1` if `stars >= 4` (positive)
  - `0` if `stars <= 3` (negative/non-positive)

---

## `Roberta.ipynb`
Purpose: Run RoBERTa sentiment classification and export normalized sentiment columns.

Steps:
1. Set local paths and create `outputs/`.
2. Load and clean review data.
3. Ensure `Review Summary` exists.
4. Download/cache RoBERTa model files locally.
5. Initialize pipeline.
6. Validate first 20 rows.
7. Process full dataset (batch inference).
8. Map raw labels to readable labels.
9. Save output file.

Output:
- `outputs/hotel_reviews_roberta_lenient_sentiment.xlsx`

Model output and conversion:
- Raw labels from model: `LABEL_0`, `LABEL_1`, `LABEL_2`
- Mapped labels:
  - `LABEL_2 -> positive`
  - `LABEL_1 -> neutral`
  - `LABEL_0 -> negative`
- Saved columns:
  - `roberta_label` (positive/neutral/negative)
  - `roberta_score` (confidence)
  - `roberta_sentiment` (binary)
- Binary conversion rule:
  - `1` for positive or neutral
  - `0` for negative

---

## `VADER.ipynb`
Purpose: Run lexicon-based sentiment scoring using VADER.

Steps:
1. Set local paths and create `outputs/`.
2. Load `hotel.xlsx`.
3. Normalize review column.
4. Validate first 20 rows.
5. Compute VADER compound score per review.
6. Build sentiment columns.
7. Save final output.

Output:
- `outputs/hotel_reviews_with_sentiment.xlsx`

Model output and conversion:
- Raw VADER value used: `compound` score (range: -1 to +1)
- Saved columns:
  - `sentiment_score` (compound score)
  - `sentiment` (binary)
- Binary conversion rule:
  - `1` if score is `>= 0`
  - `0` if score is `< 0`

---

## `sarcasm.ipynb`
Purpose: Run standalone rule-based sarcasm detection on reviews.

Steps:
1. Set local paths and create `outputs/`.
2. Load review data and normalize text.
3. Apply regex/rule patterns for sarcasm cues.
4. Validate first 20 rows.
5. Compute sarcasm fields for all rows.
6. Save output.

Output:
- `outputs/hotel_reviews_sarcasm.xlsx`

Output columns and conversion:
- `sarcasm`:
  - `1` sarcastic
  - `0` not sarcastic
- `sarcasm_confidence`: rule confidence score (heuristic)
- `sarcasm_reason`: short text reason for detected pattern
- `sarcasm_type`: mapped text label (`sarcastic` or `none`)

---

## `sarcasm+sentiment.ipynb`
Purpose: Add sarcasm signals on top of an already sentiment-scored dataset.

Steps:
1. Set local paths and create `outputs/`.
2. Load sentiment file (currently based on RoBERTa output).
3. Validate required columns.
4. Run sarcasm rules on review text.
5. Append sarcasm fields to sentiment dataframe.
6. Save combined file.

Output:
- `outputs/hotels_combined_analysis.xlsx`

Output columns and conversion:
- Keeps sentiment columns from input file
- Adds:
  - `sarcasm` (0/1)
  - `sarcasm_confidence`
  - `sarcasm_reason`
  - `sarcasm_type` (`sarcastic`/`none`)

---

## `sarcasm(BATCH processing).ipynb`
Purpose: Same sarcasm logic as `sarcasm.ipynb`, but processed in batches for scalability.

Steps:
1. Set local paths and create `outputs/`.
2. Load and validate review data.
3. Define `BATCH_SIZE`.
4. Validate first 20 rows.
5. Process rows batch-by-batch.
6. Print progress (`Processed X/Y`).
7. Save final file.

Output:
- `outputs/hotels_sarcasm_batch_processed.xlsx`

Output columns and conversion:
- `sarcasm` (0/1)
- `sarcasm_confidence`
- `sarcasm_reason`
- `sarcasm_type` (`sarcastic`/`none`)

---

## `vader+roverta+bert.ipynb`
Purpose: Merge outputs of VADER, RoBERTa, and BERT into one final comparison dataset.

Steps:
1. Set local paths and create `outputs/`.
2. Load three model output files.
3. Detect required sentiment columns in each file.
4. Align columns and row keys.
5. Merge dataframes side-by-side.
6. Save final combined file.

Output:
- `outputs/hotel_reviews_combined_sentiment_final.xlsx`

Output content:
- Contains aligned sentiment columns from all three models, so you can compare per review:
  - VADER score + binary sentiment
  - RoBERTa label/score/binary sentiment
  - BERT stars/score/binary sentiment

---

## 4) Recommended Run Order

1. `VADER.ipynb`
2. `Roberta.ipynb`
3. `BERT.ipynb`
4. `sarcasm.ipynb` (or `sarcasm(BATCH processing).ipynb`)
5. `sarcasm+sentiment.ipynb`
6. `vader+roverta+bert.ipynb`

This ensures all dependent files exist before merge notebooks run.

---

## 5) Final Produced Files Summary

- `hotel_reviews_with_sentiment.xlsx` -> VADER result
- `hotel_reviews_roberta_lenient_sentiment.xlsx` -> RoBERTa result
- `hotel_reviews_bert_full_sentiment.xlsx` -> BERT result
- `hotel_reviews_sarcasm.xlsx` -> standalone sarcasm result
- `hotels_sarcasm_batch_processed.xlsx` -> batch sarcasm result
- `hotels_combined_analysis.xlsx` -> sentiment + sarcasm combined view
- `hotel_reviews_combined_sentiment_final.xlsx` -> VADER + RoBERTa + BERT merged comparison

---

## 6) Notes

- All notebooks are configured for **local execution**.
- Model files are cached in `outputs/hf_models/` to reduce repeated downloads.
- If a notebook reports missing dependency or missing prior output file, run the upstream notebook first.

---

## 7) Streamlit Dashboard (Live Project UI)

This project now includes a detailed dashboard file: `app.py`

### Features
- Multi-page project-oriented UI:
  - **Overview** — KPI cards, file status, global sentiment distribution
  - **Model Performance** — per-model charts, confidence histograms, cross-model positive rate comparison
  - **Sarcasm Insights** — distribution, confidence, top triggers, review-level table
  - **Consensus Comparison** — vote strength, model-vs-consensus breakdown
  - **Data Explorer** — filter by hotel, traveller type, review text; download CSV
  - **Pipeline** — file roles, output availability and run order
- Reads generated Excel files directly from `outputs/`
- Interactive filters and downloadable filtered CSV

### Run locally
1. Install dependencies: `pip install -r requirements.txt`
2. Start dashboard: `streamlit run app.py`
3. Open `http://localhost:8501` in your browser
