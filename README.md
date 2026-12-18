# CSCI1409 Final Project: Kazakh and Russian Product Review Classifier (Option C)

## What This Project Does
This project classifies online product reviews written in Kazakh, Russian, and mixed Kazakh-Russian into 4 categories. I compare a simple word-level LSTM trained from scratch against a fine-tuned multilingual Transformer (`distilbert-base-multilingual-cased`) to see how well both models handle Kazakh word endings and mixed-language text.

## Folder Structure
- `data/test/test_reviews.csv` — 115 real product reviews collected and labeled by hand (`id,language,text,label`). Pushed to GitHub before running any training code.
- `notebooks/train_and_eval.ipynb` — Main Colab notebook with data loading, preprocessing, 3-seed LSTM baseline, 3-seed mDistilBERT fine-tuning, frozen-encoder ablation, plots, and a 1-cell demo.
- `results/experiments.csv` — Metrics (validation Macro-F1, test accuracy, test Macro-F1) for every run.
- `results/test_predictions.csv` — Predicted labels and class probabilities on the test set.
- `results/error_analysis.csv` — Test reviews where the fine-tuned model made mistakes.
- `results/loss_curves.png` & `results/confusion_matrix.png` — Training curves and test confusion matrix.

## Categories and Labeling Rules (Written Before Labeling)
Each review gets one of 4 labels:

1. **`delivery_service`** — Anything about shipping speed, courier service, late arrival, pickup point service, or damaged delivery packaging.
   - *Example (RU):* `"Привезли в тот же день, сервис на высоте!"` -> `delivery_service`
   - *Example (KK):* `"Жеткізу өте жылдам, курьер есік алдына дейін әкеліп берді, рахмет!"` -> `delivery_service`

2. **`product_defect`** — Broken items, parts that stop working, missing pieces, scratches, or poor build quality.
   - *Example (RU):* `"Нагревательный диск сломался на второй день. Ужас!"` -> `product_defect`
   - *Example (KK):* `"Заряд мүлдем берген жоқ."` -> `product_defect`

3. **`price_value`** — Comments focused on price, discounts, cashback, installments, or whether the item is worth the money.
   - *Example (RU):* `"Не стоит своих денег, качество максимум на тысячу тенге"` -> `price_value`
   - *Example (MIX):* `"Бұл суммаға вообще нормальный зат, қымбат брендтерден кем емес"` -> `price_value`

4. **`positive_general`** — General positive feedback praising the product overall without focusing on delivery, defects, or price.
   - *Example (KK):* `"Ұнады, әдемі екен."` -> `positive_general`
   - *Example (MIX):* `"Бәрі супер, өте ұнады! Спасибо большое продавцу!"` -> `positive_general`

### Tie-Breaker and Data Rules
- **If a review mentions two things:** Specific issues take priority in this order: `delivery_service` > `product_defect` > `price_value` > `positive_general`. For example, if a buyer says the product is good but delivery was late, it is labeled `delivery_service`.
- **Language filter:** Only Kazakh (`kk`), Russian (`ru`), and Kazakh-Russian mixed (`mixed`) reviews are used. English reviews and empty/emoji-only comments are skipped.
- **Privacy and duplicates:** Customer names, phone numbers, order IDs, and addresses are removed. No duplicate reviews or multiple reviews from the same user are included.

## Training Data and Model Weights
- **Public Training/Validation Sets:** Kazakh reviews from `IS2AI/KazSAnDRA` (GitHub) and Russian reviews from `Hplss/wb-review-dataset` (Hugging Face), checked for zero text overlap with `data/test/test_reviews.csv`.
- **Saved Model Weights:** https://drive.google.com/drive/folders/15trhJGnK6_yyoyg_hRpUcDQnk_2wQNiY?usp=sharing
- **Hardware:** Google Colab Tesla T4 GPU
- **How to Rerun:** Open `notebooks/train_and_eval.ipynb` in Google Colab (T4 GPU) and run Cells 1–4. Cell 4 recomputes the test metrics directly from `results/test_predictions.csv`.