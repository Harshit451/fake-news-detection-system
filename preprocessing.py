import re


# Publisher names
PUBLISHERS = ["reuters", "afp", "getty", "ap"]

# Website and page boilerplate that fake news sites carry
BOILERPLATE = [
    "video", "videos", "image", "images", "photo", "photos", "featured",
    "watch", "watching", "via", "youtube", "twitter", "tweet", "tweets",
    "facebook", "instagram", "screenshot", "screenshots", "click", "clicking",
    "share", "sharing", "follow", "following", "subscribe", "read", "reading",
    "advertisement", "advertisements", "ads", "com", "www", "http", "https",
    "website", "site", "story", "stories", "post", "posted",
]

SOURCE_WORDS = PUBLISHERS + BOILERPLATE

# Political words. The fake file is political clickbait and the real file is
# Reuters wire news about the same period, so these words also leak the source.
TOPIC_WORDS = [
    "trump", "clinton", "hillary", "obama", "gop", "republican",
    "republicans", "democrat", "democrats", "president", "senate",
    "congress", "washington", "election", "campaign",
]


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # Remove the leading dateline such as "WASHINGTON (Reuters) - "
    text = re.sub(r"^.*?\(Reuters\)\s*-\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def combine_and_clean(title: str, body: str) -> str:
    title = title if isinstance(title, str) else ""
    body = body if isinstance(body, str) else ""
    return clean_text(f"{title} {body}")


def remove_words(text: str, words) -> str:
    """Remove the given whole words from cleaned text."""
    if not isinstance(text, str) or not text:
        return ""
    pattern = r"\b(?:" + "|".join(words) + r")\b"
    text = re.sub(pattern, " ", text)
    return re.sub(r"\s+", " ", text).strip()
