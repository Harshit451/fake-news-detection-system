import joblib
import streamlit as st

from preprocessing import SOURCE_WORDS, TOPIC_WORDS, clean_text, remove_words


st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    model = joblib.load("model/fake_news_model.pkl")
    vectorizer = joblib.load("model/tfidf_vectorizer.pkl")
    model_stripped = joblib.load("model/fake_news_model_stripped.pkl")
    vectorizer_stripped = joblib.load("model/tfidf_vectorizer_stripped.pkl")
    return model, vectorizer, model_stripped, vectorizer_stripped


model, vectorizer, model_stripped, vectorizer_stripped = load_artifacts()

st.title("📰 Fake News Detection System")
st.write(
    "Paste a news headline and full article text below. "
    "Two models read the same text. Model 1 uses all words. "
    "Model 2 first deletes the publisher words and the political topic words, "
    "so you can see how much the result depends on them."
)


def show_result(container, title, note, model, vectorizer, text):
    with container:
        st.subheader(title)
        st.caption(note)

        if not text:
            st.warning("No words left to analyze.")
            return

        news_tfidf = vectorizer.transform([text])
        prediction = model.predict(news_tfidf)[0]
        probabilities = model.predict_proba(news_tfidf)[0]

        fake_probability = probabilities[0]
        real_probability = probabilities[1]
        max_confidence = max(fake_probability, real_probability)

        if max_confidence < 0.65:
            st.warning("⚠️ UNCERTAIN RESULT")
        elif prediction == 0:
            st.error("🚨 FAKE NEWS")
        else:
            st.success("✅ REAL NEWS")

        st.write(f"Fake probability: **{fake_probability * 100:.2f}%**")
        st.write(f"Real probability: **{real_probability * 100:.2f}%**")


news = st.text_area(
    "Enter News Content (Headline + Article Body)",
    height=220,
    placeholder="Paste the news headline and full article text here...",
)

if st.button("🔍 Detect News"):
    cleaned_news = clean_text(news)
    word_count = len(cleaned_news.split())

    if word_count == 0:
        st.warning("Please enter some news content.")
    else:
        if word_count < 15:
            st.info(
                "Short text detected (under 15 words). Predictions are much more accurate "
                "when you include both the headline and full article body."
            )

        # Model 2 sees the same text, but without the source and topic words
        stripped_news = remove_words(cleaned_news, SOURCE_WORDS + TOPIC_WORDS)

        left, right = st.columns(2)
        show_result(
            left,
            "Model 1: all words",
            "Test accuracy 98.34 % · trained on the full text",
            model,
            vectorizer,
            cleaned_news,
        )
        show_result(
            right,
            "Model 2: source + topic words removed",
            f"Test accuracy 97.85 % · trained without {len(SOURCE_WORDS) + len(TOPIC_WORDS)} "
            "publisher and topic words",
            model_stripped,
            vectorizer_stripped,
            stripped_news,
        )

        st.caption(
            "The drop between the two models is small, so the words are not the "
            "only signal. Both models still learn the writing style of the two sources."
        )

st.markdown("---")
st.caption(
    "Fake News Detection | TF-IDF (1-2 n-grams) + Logistic Regression."
)
