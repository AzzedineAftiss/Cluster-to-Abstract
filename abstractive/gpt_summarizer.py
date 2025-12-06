# abstractive/gpt_summarizer.py
import os
from openai import OpenAI

def get_client():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set.")
    return OpenAI(api_key=api_key)

def build_user_prompt(template: str, evidence: str):
    return template.replace("{EVIDENCE}", evidence.strip())

def generate_abstract_gpt(
    extracted_text: str,
    system_prompt: str,
    user_prompt_template: str,
    model: str = "gpt-4o-mini",
    temperature: float = 0.3,
    top_p: float = 0.9,
    max_tokens: int = 512,
):
    client = get_client()
    user_prompt = build_user_prompt(user_prompt_template, extracted_text)

    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return resp.choices[0].message.content.strip()
