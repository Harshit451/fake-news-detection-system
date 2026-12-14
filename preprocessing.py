import re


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
