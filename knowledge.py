
import os
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


KNOWLEDGE_FOLDER = "Knowledge_Base"


def load_knowledge():
    chunks = []

    for filename in os.listdir(KNOWLEDGE_FOLDER):
        if not filename.endswith(".txt"):
            continue

        path = os.path.join(KNOWLEDGE_FOLDER, filename)

        with open(path, "r", encoding="utf-8") as file:
            content = file.read()

        sections = re.split(
            r"(?=^#{0,3}\s*\d+\.\s+|^\d+\.\s+)",
            content,
            flags=re.MULTILINE
        )

        for section in sections:
            section = section.strip()

            if len(section) > 20:
                chunks.append({
                    "text": section,
                    "source": filename
                })

    return chunks


def translate_question(question):
    translations = {
        "ما هو الذكاء الاصطناعي":
            "What is Artificial Intelligence",

        "ما هو التعلم الخاضع للإشراف":
            "What is Supervised Learning",

        "ما هو التعلم غير الخاضع للإشراف":
            "What is Unsupervised Learning",

        "ما هو التعلم العميق":
            "What is Deep Learning",

        "ما هو تعلم الآلة":
            "What is Machine Learning",

        "ما هي الشبكات العصبية":
            "What are Neural Networks",

        "ما هي الروبوتات":
            "What is Robotics",

        "ما هي الرؤية الحاسوبية":
            "What is Computer Vision",

        "ما هي المستشعرات":
            "What is a Sensor",

        "ما هي بايثون":
            "What is Python",

        "ما هو التصنيف":
            "What is Classification",

        "ما هو الانحدار":
            "What is Regression",

        "ما هو التعلم المعزز":
            "What is Reinforcement Learning",

        "ما هو الفرق بين التعلم الخاضع للإشراف وغير الخاضع للإشراف":
            "What is the difference between supervised and unsupervised learning"
    }

    normalized_question = (
        question.strip()
        .replace("؟", "")
        .replace("?", "")
        .lower()
    )

    for arabic, english in translations.items():
        if normalized_question == arabic.lower():
            return english

    return question


def search_knowledge(question):
    question = translate_question(question)
    question_lower = question.lower()

    chunks = load_knowledge()

    if not chunks:
        return None

    documents = [chunk["text"] for chunk in chunks]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True
    )

    vectors = vectorizer.fit_transform(documents + [question])

    scores = cosine_similarity(
        vectors[-1],
        vectors[:-1]
    )[0]

    for index in scores.argsort()[::-1][:5]:
        print(
            f"Score: {scores[index]:.3f} | "
            f"Source: {chunks[index]['source']} | "
            f"Section: {chunks[index]['text'].splitlines()[0]}"
        )

    comparison_words = [
        "difference",
        "compare",
        "comparison",
        "فرق",
        "الفرق",
        "قارن",
        "مقارنة"
    ]

    is_comparison = any(
        word in question_lower
        for word in comparison_words
    )

    selected_indices = []

    if is_comparison:

        for index, chunk in enumerate(chunks):
            first_line = chunk["text"].lower().split("\n")[0]

            if (
                "difference" in first_line
                or "comparison" in first_line
                or "الفرق" in first_line
            ):
                selected_indices.append(index)

        topic_aliases = {
            "machine learning": ["machine learning", "(ml)"],
            "deep learning": ["deep learning", "(dl)"],
            "artificial intelligence": [
                "artificial intelligence",
                "(ai)"
            ]
        }

        for topic, aliases in topic_aliases.items():
            if topic in question_lower:
                for index, chunk in enumerate(chunks):
                    first_line = chunk["text"].lower().split("\n")[0]

                    if (
                        topic in first_line
                        or any(
                            alias in first_line
                            for alias in aliases
                        )
                    ):
                        if index not in selected_indices:
                            selected_indices.append(index)

    else:

        ranked_indices = scores.argsort()[::-1]

        topic_terms = [
            "deep learning",
            "machine learning",
            "artificial intelligence",
            "supervised learning",
            "unsupervised learning",
            "reinforcement learning",
            "neural networks",
            "computer vision",
            "robotics",
            "sensors",
            "sensor",
            "python",
            "classification",
            "regression"
        ]

        matched_topics = [
            topic for topic in topic_terms
            if topic in question_lower
        ]

        if matched_topics:
            target_topic = max(matched_topics, key=len)

            for index in ranked_indices:
                first_line = (
                    chunks[index]["text"]
                    .splitlines()[0]
                    .lower()
                )

                is_sensor_match = (
                    target_topic in ["sensor", "sensors"]
                    and "sensor" in first_line
                )

                is_topic_match = (
                    target_topic in first_line
                    or is_sensor_match
                )

                is_definition = (
                    "what is" in first_line
                    or "what are" in first_line
                )

                if (
                    scores[index] >= 0.10
                    and is_topic_match
                    and is_definition
                ):
                    selected_indices.append(index)
                    break

        else:
            question_words = set(
                re.findall(r"[a-zA-Z]+", question_lower)
            )

            for index in ranked_indices:
                first_line = (
                    chunks[index]["text"]
                    .splitlines()[0]
                    .lower()
                )

                heading_words = set(
                    re.findall(r"[a-zA-Z]+", first_line)
                )

                if (
                    scores[index] >= 0.20
                    and len(question_words & heading_words) >= 2
                ):
                    selected_indices.append(index)
                    break

    if not selected_indices:
        return None

    context = "\n\n".join(
        chunks[index]["text"]
        for index in selected_indices
    )

    sources = list(dict.fromkeys(
        chunks[index]["source"]
        for index in selected_indices
    ))

    return context, ", ".join(sources)
