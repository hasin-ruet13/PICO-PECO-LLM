# terminal > chmod +x 3C_run_LLM_parallel_4.sh
#          > nohup ./3C_run_LLM_parallel_4.sh

import argparse
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch
from tqdm import tqdm

# --------------------------------------------------------
# Parse arguments
# --------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--input", type=str, required=True, help="Input CSV file (chunk of PubMed)")
parser.add_argument("--output", type=str, required=True, help="Output TXT file")
#parser.add_argument("--gpu", type=int, default=0, help="GPU id (set automatically with CUDA_VISIBLE_DEVICES)")
parser.add_argument("--model_id", type=str, required=True, help="Hugging Face model ID")

args = parser.parse_args()

#print(f" Running on GPU {args.gpu} | Input: {args.input} | Output: {args.output}")

# --------------------------------------------------------
# Setup model (load fully on this GPU only)
# --------------------------------------------------------
model_id = args.model_id


from huggingface_hub import login

# Replace 'your_token_here' with your actual Hugging Face token
login(token="your_token_here")

print("Successfully logged in!")


# Auto-select dtype
if torch.cuda.is_available():
    cap_major, cap_minor = torch.cuda.get_device_capability()
    if cap_major >= 8:  # Ampere or newer
        dtype = torch.bfloat16
    else:               # V100 and older
        dtype = torch.float16
else:
    dtype = torch.float32

#print(f"Using dtype: {dtype} on {device_str}")

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto", #{"": device_str},
    torch_dtype=dtype,
)

tokenizer = AutoTokenizer.from_pretrained(model_id)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,

)

# --------------------------------------------------------
# System prompt
# --------------------------------------------------------


system_prompt = (
    """your_prompt_here
""")

# --------------------------------------------------------
# Load chunk of PubMed abstracts
# --------------------------------------------------------
df = pd.read_csv(args.input)

# Compute approximate length (tokenizer can be used for precision, but len() works too)
df["input_len"] = df["Title"].fillna("").str.len() + df["Abstract"].fillna("").str.len()

# Sort by length (descending: longest first)
df = df.sort_values("input_len", ascending=False).reset_index(drop=True)

# --------------------------------------------------------
# Process and stream save
# --------------------------------------------------------
with open(args.output, "w", encoding="utf-8") as f:
    for _, row in tqdm(df.iterrows(), total=len(df)):
    #for _, row in tqdm(df.head(10).iterrows(), total=10):
        pmid = str(row["PMID"])
        article_text = f"{row['PMID']} {row['Title']} {row['Abstract']}"

        '''messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": article_text},
        ]'''
        if model_id == "meta-llama/Llama-3.2-3B-Instruct":
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": article_text},
            ]
        elif model_id == "google/gemma-2-9b-it":
            messages = [
                {"role": "user", "content": system_prompt + "\n" + article_text}
            ]

        try:
            outputs = pipe(
                messages,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.0001,
                top_p=0.95,
                top_k=40,
            )

            gen = outputs[0]["generated_text"]

            if isinstance(gen, str):
                assistant_reply = gen
            elif isinstance(gen, list):
                assistant_reply = ""
                for m in gen:
                    if isinstance(m, dict) and m.get("role") == "assistant":
                        assistant_reply = m.get("content", "")
                        break
            else:
                assistant_reply = str(gen)

        except Exception as e:
            assistant_reply = f"⚠️ ERROR: {e}"

        # Write immediately
        f.write(f"PMID: {pmid}\n")
        f.write(assistant_reply.strip())
        f.write("\n" + "="*80 + "\n")
        f.flush()

print("✅ Finished")
