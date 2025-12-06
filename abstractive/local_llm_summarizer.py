from unsloth import FastLanguageModel
from datasets import Dataset
from tqdm import tqdm

ALPACA_PROMPT = """Below is an instruction describing a summarization task.

### Instruction:
Write a PubMed-style abstract ONLY from the provided evidence.
Background → Objective → Methods → Results → Conclusion.

### Input:
{evidence}

### Response:
"""

def load_unsloth_model(model_id="llama"):
    if model_id == "mistral":
        name = "unsloth/Mistral-Nemo-Base-2407-bnb-4bit"
    else:
        name = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=name,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    return FastLanguageModel.for_inference(model), tokenizer

def summarize_local_llm(ds: Dataset, model_id="llama", column="article"):
    model, tokenizer = load_unsloth_model(model_id)
    generations = []

    for item in tqdm(ds, desc=f"Running {model_id}"):
        prompt = ALPACA_PROMPT.format(evidence=item[column])
        inputs = tokenizer([prompt], return_tensors="pt")
        outputs = model.generate(**inputs, max_new_tokens=350)
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
        generations.append(decoded.split("### Response:")[-1].strip())

    return generations
