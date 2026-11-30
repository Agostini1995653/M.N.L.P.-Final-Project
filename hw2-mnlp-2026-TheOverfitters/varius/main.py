from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset, load_from_disk
from utils import from_jsonl_to_dict
from pathlib import Path
from pprint import pprint
import json
from tqdm import tqdm

CHUNKS_FILE_NAME = "TheOverfitters-test-distilbert_base_uncased-CE_RR.jsonl"
DATASET_NAME = "sapienzanlp-course-materials/hw-mnlp-2026"
MODELS_NAME = ["HuggingFaceTB/SmolLM2-360M-Instruct"]
BATCH_SIZE = 32

# Checking if the dataset is locally stored
local_dataset_path = Path("hw_dataset")

if local_dataset_path.exists():
    ds = load_from_disk("hw_dataset")
else:
    ds = load_dataset(DATASET_NAME)

ds_test = ds["test"]
retrieved_chunks_dict = from_jsonl_to_dict(CHUNKS_FILE_NAME)

model_name = MODELS_NAME[0]
model = AutoModelForCausalLM.from_pretrained(model_name, device_map = "auto")
tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side = "left")

# Generate responses and save to baseline.jsonl
with open("baseline.jsonl", "w") as output_file:
    for i in tqdm(range(0, len(ds_test), BATCH_SIZE), total=(len(ds_test) + BATCH_SIZE - 1) // BATCH_SIZE):
        batch = ds_test[i : i + BATCH_SIZE]
        queries = batch["query"]
        query_ids = batch["query_id"]
        short_answers = batch["short_answer"]
        
        formatted_prompts = [
            [{"role": "user", "content": query}]
            for query in queries
        ]
        
        model_input = tokenizer.apply_chat_template(formatted_prompts,add_generation_prompt=True, padding=True, return_tensors="pt").to(model.device)
        
        # Left padding makes the end of the sentece the same for every prompt
        input_length = model_input.input_ids.shape[1]
        
        generated_ids = model.generate(**model_input, max_new_tokens=100, do_sample=True, temperature=0.3, repetition_penalty=1.2)
        
        responses = tokenizer.batch_decode(generated_ids[:, input_length:], skip_special_tokens=True)
        
        for query_id, query, response, short_answer in zip(query_ids, queries, responses, short_answers):
            result = {
                "query_id": query_id,
                "query": query,
                "response": response,
                "short_answer": short_answer
            }
            output_file.write(json.dumps(result) + "\n")
            
        output_file.flush()