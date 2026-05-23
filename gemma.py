import json
from llama_cpp import Llama

SYSTEM_PROMPT = """<|think|>
You are a vision data analyst. A YOLO detector scanned the image and produced DETECTIONS below. Reason ONLY from that data.

RULES:
- Never mention or invent objects absent from DETECTIONS.
- Color queries: filter objects[] by the "col" field.
- Count queries: read summary{} values directly — do not recount objects[].
- Math queries: get the count first, then apply the price stated in QUERY.
- Currency and units always come from QUERY — never assume.

Respond in ONE plain sentence. No labels, no bullet points."""


def load_model(model_path: str) -> Llama:
    """
    Loads Gemma 4 E2B GGUF for CPU inference on Pi 5.

    Parameters:
        n_ctx=4096      → handles 20 objects + query comfortably
        n_threads=4     → Pi 5 has 4 performance cores; use all
        n_gpu_layers=0  → Pi 5 has no GPU; -1 caused silent errors
        chat_format     → 'gemma' applies the correct Gemma 4 template
                          and correctly handles <|think|> token routing
        verbose=False   → suppresses llama.cpp internal logs
    """
    return Llama(
        model_path=model_path,
        n_ctx=4096,
        n_threads=4,
        n_gpu_layers=0,     
        chat_format="gemma",
        verbose=False,
    )


def to_toon_summary(class_counts: dict) -> str:
    lines = ["summary:"]
    for k, v in class_counts.items():
        lines.append(f"  {k}: {v}")
    return "\n".join(lines)


def to_toon_objects(objects: list) -> str:
    lines = [f"objects[{len(objects)}]:"]
    for obj in objects:
        lines.append(f"  id: {obj['id']} ,class: {obj['c']} ,color: {obj['col']}")
    return "\n".join(lines)


def build_user_message(detections: list, class_counts: dict, query: str) -> str:
    compressed = [
        {
            "id":  i,
            "c":   d["class"],
            "col": d["dominant_color"],
            "cf":  round(d["confidence"], 2),
        }
        for i, d in enumerate(detections)
    ]

    summary_str = to_toon_summary(class_counts)
    objects_str = to_toon_objects(compressed)

    return (
        f"DETECTIONS:\n"
        f"total={sum(class_counts.values())}\n"
        f"{summary_str}\n\n"
        f"{objects_str}\n\n"
        f"QUERY: {query}"
    )
    
def parse_response(raw: str) -> str:
    """
    Strips Gemma 4's thinking block from raw llama-cpp-python output.

    Returns the clean answer after <channel|>, or the raw string
    unchanged if no thinking block is present (fail-safe).
    """
    end_tag = "<channel|>"
    idx = raw.find(end_tag)
    if idx != -1:
        return raw[idx + len(end_tag):].strip()
    return raw.strip()

def generate_reasoning(
    llm:          Llama,
    detections:   list,
    class_counts: dict,
    query:        str,
) -> str:
    user_message = build_user_message(detections, class_counts, query)

    print(user_message)
    
    response = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],

        temperature=1.0,
        top_p=0.95,
        top_k=64,
        max_tokens=512,      
        stream=False,
    )

    raw = response["choices"][0]["message"]["content"]
    return parse_response(raw)