import spacy
from collections import Counter
import string
from langdetect import detect


# Map language code to spaCy model
SUPPORTED_LANG_MODELS = {
    "en": "en_core_web_sm",
    "fr": "fr_core_news_sm",
    "es": "es_core_news_sm",
    "de": "de_core_news_sm",
    "zh-cn": "zh_core_web_sm",
    "ja": "ja_core_news_sm"
}

def detect_language(text):
    try:
        lang = detect(text)
        return lang.lower()
    except:
        return "en"  # Fallback

def load_nlp_model(lang_code):
    model_name = SUPPORTED_LANG_MODELS.get(lang_code)
    if not model_name:
        print(f"[INFO] Language '{lang_code}' not supported, defaulting to English.")
        model_name = SUPPORTED_LANG_MODELS["en"]
    return spacy.load(model_name)

def extract_conversational_style(text, top_n_words=10):
    lang_code = detect_language(text)
    nlp = load_nlp_model(lang_code)
    doc = nlp(text)

    words = [token.text.lower() for token in doc if token.is_alpha]
    num_words = len(words)
    unique_words = set(words)

    sentence_lengths = [len([token for token in sent if token.is_alpha]) for sent in doc.sents]
    avg_sentence_length = sum(sentence_lengths) / len(sentence_lengths) if sentence_lengths else 0

    avg_word_length = sum(len(w) for w in words) / num_words if num_words else 0
    ttr = len(unique_words) / num_words if num_words else 0

    word_freq = Counter(words)
    most_common_words = [w for w, _ in word_freq.most_common(top_n_words)]

    punctuation = [token.text for token in doc if token.is_punct or token.text in ["...", "?!", "!!"]]
    punctuation_freq = Counter(punctuation)

    responses = [line.strip() for line in text.split("\n") if line.strip()]
    response_lengths = [len([token for token in nlp(resp) if token.is_alpha]) for resp in responses]
    avg_response_length = sum(response_lengths) / len(response_lengths) if response_lengths else 0

    return {
        "avg_word_length": round(avg_word_length, 2),
        "avg_sentence_length": round(avg_sentence_length, 2),
        "avg_response_length": round(avg_response_length, 2),
        "ttr": round(ttr, 2),
        "common_words": most_common_words,
        "punctuation": dict(punctuation_freq),
        "lang": lang_code
    }

def generate_prompt_style_block(style_features):
    return f"""
Speak in the style of a person who uses the following conversational patterns (language detected: {style_features['lang']}):

- Average word length: about {style_features['avg_word_length']} characters  
- Average sentence length: around {style_features['avg_sentence_length']} words per sentence  
- Average response length: about {style_features['avg_response_length']} words per response  
- Vocabulary: {'diverse' if style_features['ttr'] > 0.7 else 'repetitive'}, with a Type-Token Ratio (TTR) of {style_features['ttr']}  
- Favorite words: frequently uses {", ".join(f'"{w}"' for w in style_features['common_words'])}  
- Punctuation style: uses informal marks like {", ".join(f'"{p}"' for p in style_features['punctuation'].keys())}  

Emphasize a casual, friendly tone — like someone chatting with a close friend.
""".strip()


# 🔄 Example usage
if __name__ == "__main__":
    sample_text = """
Bueno, pues estaba caminando por la calle y, de repente, alguien me saludó!!
Ni siquiera sabía quién era... pero saludé de vuelta.
Un poco raro, ¿no? Jaja.
"""

    features = extract_conversational_style(sample_text)
    prompt_block = generate_prompt_style_block(features)

    print(prompt_block)

