# Viva Answer Sheet — Fake News Detection

Short answers for the questions most likely to come up in the evaluation.
All numbers below are measured by the scripts in this repo.

## 1. Why TF-IDF and Logistic Regression?

- TF-IDF gives a word more weight when it is common in one article and rare in the other articles. I used 1–2 word groups, so short phrases such as `featured image` count as one feature.
- Logistic Regression is fast, uses little memory, and gives a probability. The app needs the probability to show the confidence and the "uncertain" warning.
- The model weights are easy to read. I can name the strongest words, for example `video` (−13.3 → fake) and `reuters` (+8.1 → real).
- Training takes under a second on 39,074 articles with 20,000 features, and gives 98.34 %. A deep model was not needed for this data.

## 2. What is the source-bias result?

- The data is not two equal kinds of writing. The real file is Reuters wire news. The fake file is political clickbait from websites.
- Word shares, fake / real: `image` 49 % / 1.3 %, `via` 54 % / 2.2 %, `featured` 44 % / 0.4 %, `reuters` 1.2 % / 23 %.
- 259 of the 20,000 features are publisher or website words. They hold 3.5 % of the total model weight.
- So part of the score comes from **where** the article was published, not from the writing. `source_word_ablation.py` measures this.

## 3. Why does the stripped model still score 97.85 %?

- I removed 59 publisher, website and political words before training. The score fell only 0.49 points (98.34 → 97.85). The source words alone cost 0.05 points.
- The two files also differ in topic and style. After the removal the model uses `just`, `wednesday`, `tuesday`, `thursday`, `gop`, `hillary`, and `said` (in 93.7 % of real articles).
- With 20,000 features, the model has many other ways to learn the same difference between the two files.
- This shows the dataset is easy to split. It does not show that the model understands truth.

## 4. How does it do on new or short text?

- Short text is weak. One headline gave 73.8 % ("Pope Francis endorses Donald Trump"). The app shows a warning under 15 words.
- The 98 % is measured on the same two websites as training. Text from another site, or another subject, will score lower, because the words are different.
- Model 2 shows the difference: a Reuters-style sample scored real 98.83 % in model 1, and 95.08 % in model 2 after the publisher and topic words were deleted.
- The honest answer: the model finds word patterns. It does not check facts.

## 5. Why not use only one algorithm?

`compare_models.py` trains seven algorithms on the same 20,000 TF-IDF features
and the same 80/20 split (`random_state=42`).

| Model | Accuracy | Fake F1 | Real F1 | Macro F1 | Train time |
|---|---|---|---|---|---|
| Logistic Regression (used in the app) | 98.34 % | 0.982 | 0.985 | 0.983 | 0.5 s |
| Multinomial Naive Bayes | 94.19 % | 0.937 | 0.946 | 0.942 | < 0.1 s |
| Linear SVC | 98.68 % | 0.986 | 0.988 | 0.987 | 1.4 s |
| SGD Classifier (hinge loss) | 98.52 % | 0.984 | 0.986 | 0.985 | 0.2 s |
| Passive Aggressive (SGD, pa1) | **98.77 %** | 0.987 | 0.989 | 0.988 | 0.3 s |
| Decision Tree | 94.43 % | 0.939 | 0.949 | 0.944 | 80.9 s |
| Random Forest (100 trees) | 97.50 % | 0.972 | 0.977 | 0.975 | 18.2 s |

- Four models reach 98 % or more, and they are close. Passive Aggressive is
  slightly best, but it does not give probabilities, so the app cannot show a
  confidence number with it.
- Logistic Regression stays in the app because it is fast, gives probabilities,
  and its weights are easy to read.
- The small difference between the strong models shows that the TF-IDF features
  do most of the work. A different model does not fix the source-bias problem.

## Key numbers to remember

| Item | Value |
|---|---|
| Articles before / after cleaning | 44,898 / 39,074 |
| Class split | 17,878 fake, 21,196 real |
| Model 1 accuracy (all words) | 98.34 % |
| Model 2 accuracy (59 words removed) | 97.85 % |
| Drop without source words only | 0.05 points |
| Best accuracy in the comparison | 98.77 % (Passive Aggressive) |
| Short headline test | 73.8 % |
| TF-IDF features | 20,000 (1–2 word groups) |

## Scripts to show

| Question | Command |
|---|---|
| Main results | `python train.py` |
| Second model | `python train_stripped_model.py` |
| Source-word ablation | `python source_word_ablation.py` |
| Model comparison | `python compare_models.py` |
| Row counts | `python check_cleaned_dataset.py` |
| The app | `streamlit run app.py` |
