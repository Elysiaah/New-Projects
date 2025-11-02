import cv2
import json
import numpy as np
from paddleocr import PaddleOCR
from langdetect import detect, DetectorFactory
import os

DetectorFactory.seed = 42  # Ensure consistent results

LANG_MAP = {
    "en": "en",
    "zh-cn": "ch",
    "zh-tw": "ch",
    "ja": "japan",
    "ko": "korean",
    "fr": "french",
    "de": "german",
    "es": "spanish",
    "it": "italian",
    "ru": "russian",
    "ar": "arabic",
    "th": "thai",
    "pt": "portuguese",
    "hi": "hi",
    "bn": "bn"
    # Extend if needed
}

def determine_speaker(box, img_width):
    x_center = np.mean([pt[0] for pt in box])
    return "Speaker" if x_center < img_width / 2 else "User"

def detect_text_language(image):
    # First pass with English to extract raw text
    temp_ocr = PaddleOCR(use_angle_cls=True, lang='en')
    result = temp_ocr.ocr(image)  # ✅ Removed `cls=True`

    raw_text = ' '.join([line[1][0] for line in result[0]]) if result and result[0] else ""
    if not raw_text.strip():
        return 'en'
    try:
        lang_code = detect(raw_text)
        return LANG_MAP.get(lang_code, 'en')
    except Exception:
        return 'en'


def extract_chat_conversation(image_path, output_path='conversation.json'):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"❌ Cannot read image: {image_path}")
    h, w = image.shape[:2]

    # 🔍 Step 1: Detect language
    lang = detect_text_language(image)
    print(f"🔠 Detected language: {lang}")

    ocr = PaddleOCR(use_angle_cls=True, lang=lang)
    result = ocr.predict(image)

    if not result or not isinstance(result[0], dict):
        raise ValueError("❌ OCR output format is invalid or not recognized.")

    result_dict = result[0]
    boxes = result_dict.get('rec_polys', [])
    texts = result_dict.get('rec_texts', [])
    scores = result_dict.get('rec_scores', [])

    messages = []
    for box, text, score in zip(boxes, texts, scores):
        if score < 0.5 or not text.strip():
            continue
        speaker = determine_speaker(box, image.shape[1])
        top = min(pt[1] for pt in box)
        messages.append({
            "speaker": speaker,
            "text": text.strip(),
            "top": top
        })

    messages.sort(key=lambda x: x["top"])

    conversation_json = {
        "conversation": [
            {"speaker": m["speaker"], "text": m["text"]}
            for m in messages
        ]
    }


    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(conversation_json, f, indent=2, ensure_ascii=False)

    print(f"✅ Conversation saved to {output_path}")
    return conversation_json

# Example usage
if __name__ == "__main__":
    conversation = extract_chat_conversation("D:/WangBoJia/tialimg.png")
    print(json.dumps(conversation, indent=2, ensure_ascii=False))
