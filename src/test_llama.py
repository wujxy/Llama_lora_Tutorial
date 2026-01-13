import argparse
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_data(input_data_path):
    """Load prompts from input data JSON file."""
    with open(input_data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def main(args):
    # Load test data
    print(f"Loading test data from {args.input_data}...")
    test_data = load_data(args.input_data)
    print(f"Loaded {len(test_data)} test samples.\n")

    # Load model and tokenizer
    print(f"Loading model from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    print("Model loaded successfully.\n")

    # Process each prompt
    for item in test_data:
        prompt_id = item.get("id", "N/A")
        prompt_text = item["prompt"]
        prompt_type = item.get("type", "general")

        print(f"{'='*60}")
        print(f"[ID: {prompt_id}] Type: {prompt_type}")
        print(f"Prompt: {prompt_text}")
        print(f"{'-'*60}")
        print("Response:")

        # Tokenize input
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

        # Generate response
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        # Decode and print response
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(response)
        print()


if __name__ == "__main__":
    # Option parsing
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model")
    parser.add_argument("--input_data", type=str, required=True, help="Path to the input data")
    args = parser.parse_args()
    main(args)
