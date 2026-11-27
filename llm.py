
import json
import urllib.request


def generate_answer(question, context):
    url = "http://localhost:11434/api/chat"

    prompt = f"""
You are an AI Student Assistant.

Your role is to answer educational questions about:
Artificial Intelligence, Machine Learning, Deep Learning,
Python, Robotics, Sensors, Computer Vision, and related technical topics.

Rules:
1. Answer in the same language as the user's question.
2. Give a clear, accurate, and helpful answer.
3. Keep simple questions short.
4. For questions asking about differences or comparisons,
   explain BOTH concepts and clearly compare them.
   Do not define only one concept.
5. Use headings or bullet points when they make comparisons clearer.
6. Never show internal reasoning.
7. Use the provided context when it is relevant to the question.
8. If the context is missing or insufficient, use general knowledge
   to answer AI-related questions.
9. Never invent information or sources.
10. If the question is unrelated to AI or technical topics,
    politely explain that this assistant focuses on AI and related topics.
11. If you are unsure, say so.

Knowledge Base Context:
{context}

User Question:
{question}

Return your response in exactly this format:

SOURCE: KNOWLEDGE_BASE, GENERAL, or OUT_OF_SCOPE
ANSWER: Your answer here
"""

    data = {
        "model": "qwen3:4b",
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0.2
        }
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))

        raw_answer = result["message"]["content"].strip()

        if "</think>" in raw_answer:
            raw_answer = raw_answer.split("</think>", 1)[1].strip()

        source = "GENERAL"

        if "SOURCE:" in raw_answer:
            source_line = raw_answer.split("SOURCE:", 1)[1].split("\n")[0]
            source = source_line.strip().upper()

        if "ANSWER:" in raw_answer:
            answer = raw_answer.split("ANSWER:", 1)[1].strip()
        else:
            answer = raw_answer

        if "OUT_OF_SCOPE" in source:
            return answer, "OUT_OF_SCOPE"

        if "KNOWLEDGE_BASE" in source and context.strip():
            return answer, "KNOWLEDGE_BASE"

        return answer, "GENERAL"

    except Exception as error:
        return f"Error connecting to Ollama: {error}", "ERROR"
