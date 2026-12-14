# Fake News Detection System

A machine learning project that classifies a news article as **FAKE** or **REAL**.
It uses TF-IDF text features and a Logistic Regression model, and it runs in a
Streamlit web app.

![Fake News Detection app](assets/app_screenshot.png)

## Results

The model was trained on 39,074 cleaned articles and tested on 7,815 articles
that it did not see during training.

| Metric | Value |
|---|---|
| Test accuracy | **98.34 %** |
| Fake news precision / recall | 0.99 / 0.98 |
| Real news precision / recall | 0.98 / 0.99 |
| Macro F1 score | 0.98 |

Split: 80 % train / 20 % test, `random_state=42`, stratified by label.

### Second model, without source and topic words

`train_stripped_model.py` trains a second model. It deletes 59 words from the
text before the TF-IDF step: publisher words (`reuters`, `afp`, `getty`, `ap`),
website words (`video`, `image`, `featured`, `via`, `twitter` and others) and
political topic words (`trump`, `clinton`, `president` and others).

| Metric | Value |
|---|---|
| Clean rows after removal | 39,023 |
| Test accuracy | **97.85 %** |
| Fake news precision / recall | 0.98 / 0.97 |
| Real news precision / recall | 0.98 / 0.99 |

The app shows both models side by side, so you can compare them on the same text.
The second model saves its files as `model/fake_news_model_stripped.pkl` and
`model/tfidf_vectorizer_stripped.pkl`, so the first model does not change.

### Model comparison

`compare_models.py` trains seven algorithms on the same 20,000 TF-IDF features
and the same 80/20 split, so the numbers can be compared.

| Model | Accuracy | Fake F1 | Real F1 | Macro F1 | Train time |
|---|---|---|---|---|---|
| Logistic Regression (used in the app) | 98.34 % | 0.982 | 0.985 | 0.983 | 0.5 s |
| Multinomial Naive Bayes | 94.19 % | 0.937 | 0.946 | 0.942 | < 0.1 s |
| Linear SVC | 98.68 % | 0.986 | 0.988 | 0.987 | 1.4 s |
| SGD Classifier (hinge loss) | 98.52 % | 0.984 | 0.986 | 0.985 | 0.2 s |
| Passive Aggressive (SGD, pa1) | **98.77 %** | 0.987 | 0.989 | 0.988 | 0.3 s |
| Decision Tree | 94.43 % | 0.939 | 0.949 | 0.944 | 80.9 s |
| Random Forest (100 trees) | 97.50 % | 0.972 | 0.977 | 0.975 | 18.2 s |

The script prints the table and also writes `model_comparison.csv`.
The app still uses Logistic Regression. It is fast, it gives probabilities for
the confidence display, and its weights are easy to read. The three models above
98 % are close to each other, so the choice of model matters less than the data.

### Charts

![Fake and real article counts](fake_vs_real_news_dark.png)

![Share of fake and real articles](fake_real_pie_chart.png)

![Article length for fake and real news](article_length_boxplot.png)

The charts come from `graph.py`, `pie_chart.py` and `article_length_boxplot.py`.
Each script reads `dataset/Fake.csv` and `dataset/True.csv` and writes its image.

## Dataset

| File | Rows | Label |
|---|---|---|
| `dataset/Fake.csv` | 23,481 | 0 (fake) |
| `dataset/True.csv` | 21,417 | 1 (real) |
| Total before cleaning | 44,898 | |
| Total after cleaning | 39,074 | |

Cleaning removes 5,793 duplicate rows and rows with fewer than 10 words.
The data has no missing values in the `title` and `text` columns.

The CSV files are not in git, because they are about 230 MB in total.
Download the Kaggle **Fake and Real News Dataset** and put `Fake.csv` and
`True.csv` in the `dataset/` folder. Each file needs the columns
`title`, `text`, `subject` and `date`.

## How it works

1. **Load** `Fake.csv` and `True.csv` and add the label column.
2. **Clean** the text in `preprocessing.py`:
   - remove the leading dateline, for example `WASHINGTON (Reuters) - `
   - remove URLs and `@mentions`
   - make the text lowercase
   - keep only letters, digits and spaces
   - join the title and the body into one `content` column
3. **Vectorize** with TF-IDF: 1-2 word groups, 20,000 features, `max_df=0.7`,
   `min_df=3`, English stop words removed.
4. **Train** Logistic Regression with `C=2.0` and `max_iter=1000`.
5. **Save** the model and the vectorizer as `.pkl` files in `model/`.
6. **Predict** new text with the same cleaning function, so the app sees the
   same kind of text as the training data.

## Setup

You need Python 3.10 or newer.

```bash
# 1. Go to the project folder
cd fake-news-detection-system

# 2. Create and start a virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# macOS or Linux
source venv/bin/activate

# 3. Install the packages
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

Then open http://127.0.0.1:8501 in your browser. Type a headline and the article
text, then click **Detect News**.

Run the app from the project root. The app loads `model/fake_news_model.pkl`
and `model/tfidf_vectorizer.pkl` with a relative path.

### Train the model again (optional)

The trained model is already in `model/`, so you do not need this step.

```bash
python train.py
```

This prints the accuracy, the classification report and the confusion matrix,
then it writes new `.pkl` files into `model/`.

### Command line prediction (optional)

```bash
python predict.py
```

## Project files

| File | What it does |
|---|---|
| `app.py` | Streamlit web app. Paste text, get a result from both models, side by side. |
| `preprocessing.py` | Text cleaning. Used by training, the app and the scripts. |
| `train.py` | Trains the model and the vectorizer, prints the results, saves the `.pkl` files. |
| `train_stripped_model.py` | Trains the second model, without the 59 source and topic words. Saves the `*_stripped.pkl` files. |
| `compare_models.py` | Trains seven algorithms on the same features and prints the comparison table. Writes `model_comparison.csv`. |
| `predict.py` | Command line prediction. |
| `export_clean_data.py` | Writes the cleaned data to `dataset/fake_only_content.csv` and `dataset/true_only_content.csv`. Uses the same steps as `train.py`. |
| `check_raw_dataset.py` | Prints the row counts of the raw data. |
| `check_cleaned_dataset.py` | Prints the row counts after cleaning. |
| `null_values.py` | Prints the missing value counts. |
| `graph.py` | Bar chart of fake and real article counts. |
| `article_length_boxplot.py` | Box plot that compares the article length (word count) of fake and real news. Writes `article_length_boxplot.png`. |
| `pie_chart.py` | Pie chart of fake and real article counts. |
| `source_word_ablation.py` | Measures how far the accuracy falls when source words, and then source and topic words, are removed. Saves nothing. |
| `requirements.txt` | Python packages. |

## Limits

- **The model learns the publisher and the topic, not the truth of the article.**
  Words such as `reuters` appear in 23 % of the real articles and in 1.2 % of
  the fake articles. Words such as `image` (49 % fake, 1.3 % real), `via`
  (54 % / 2.2 %) and `featured` (44 % / 0.4 %) are common in the fake articles.
  So a high score can come from where the text was published.
  `source_word_ablation.py` measures this. It trains the model again with the
  same data, split and settings, but first deletes the words from the text:

  | Text used for training | Accuracy | Change |
  |---|---|---|
  | Baseline, all words | 98.34 % | - |
  | Without `reuters` | 98.31 % | -0.03 points |
  | Without 44 source words (publisher names and website words) | 98.28 % | -0.05 points |
  | Without source words and political topic words (59 words) | 97.85 % | -0.49 points |

  The drop is small because the source words are only 259 of the 20,000 features
  and only 3.5 % of the model weight. Other words carry the same information.
  The fake file is political clickbait and the real file is Reuters wire news,
  so the two files differ in topic and in style. This means 98 % is a good score
  for this dataset, but it is not a measure of general skill. Articles from a
  different website, or about a different subject, will score lower.
- **Short text is not reliable.** A single headline can give a close result.
  Better results come from the headline plus the full body. The app shows a
  warning when the text has fewer than 15 words.
- **The app shows "uncertain" when the top probability is under 65 %.** The
  wording is then near the decision boundary.
- The project does not check the facts in an article. It only learns word
  patterns from the training data.
