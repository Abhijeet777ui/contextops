import sys
import os
import time

# Add parent to path to import contextops
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from contextops.core.models import ContextBundle, ContextItem, ContextType
from contextops.core.engine import analyze

try:
    from datasets import load_dataset
    HAS_DATASETS = True
except ImportError:
    HAS_DATASETS = False

try:
    from groq import Groq
    HAS_GROQ = True
except ImportError:
    HAS_GROQ = False

# PASTE YOUR GROQ API KEY HERE:
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

def safe_generate(client, prompt):
    """Generates content with automatic retry on 429."""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            chat_completion = client.chat.completions.create(
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                model="llama-3.1-8b-instant",
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "rate limit" in err_str.lower():
                print(f"  [Rate Limit Hit] Attempt {attempt+1}/{max_retries}. Sleeping 5s...")
                time.sleep(5)
            else:
                print(f"  [Error] {e}")
                return ""
    return ""

def get_qa_data(num_samples=10):
    if not HAS_DATASETS:
        print("Please pip install datasets")
        return []
    
    print("Loading MS MARCO dataset...")
    dataset = load_dataset("ms_marco", "v1.1", split="validation", streaming=True)
    
    data = []
    for row in dataset:
        if len(row["answers"]) > 0 and row["answers"][0].strip():
            docs = [p for p in row["passages"]["passage_text"][:5]]
            data.append({
                "query": row["query"],
                "answer": row["answers"][0],
                "docs": docs
            })
            if len(data) >= num_samples:
                break
    return data

def construct_payloads(query: str, docs: list[str]):
    system_base = "You are an AI assistant. Answer the user's query based ONLY on the provided documents. Keep your answer concise."
    
    # 1. Healthy
    b_healthy = ContextBundle(items=[ContextItem(type=ContextType.SYSTEM, content=system_base), ContextItem(type=ContextType.MESSAGE, content=query)])
    for i, d in enumerate(docs):
        b_healthy.items.append(ContextItem(type=ContextType.RETRIEVAL, content=d, source=f"d{i}"))
        
    # 2. Mild Redundancy
    b_mild = ContextBundle(items=[ContextItem(type=ContextType.SYSTEM, content=system_base), ContextItem(type=ContextType.MESSAGE, content=query)])
    b_mild.items.append(ContextItem(type=ContextType.RETRIEVAL, content=docs[0], source="d0"))
    b_mild.items.append(ContextItem(type=ContextType.RETRIEVAL, content=docs[0], source="d0_dup"))
    for i, d in enumerate(docs[1:]):
        b_mild.items.append(ContextItem(type=ContextType.RETRIEVAL, content=d, source=f"d{i+1}"))
        
    # 3. Severe Redundancy
    b_severe = ContextBundle(items=[ContextItem(type=ContextType.SYSTEM, content=system_base), ContextItem(type=ContextType.MESSAGE, content=query)])
    for _ in range(10):
        b_severe.items.append(ContextItem(type=ContextType.RETRIEVAL, content=docs[0], source="d0_dup"))
    
    # 4. Formatting Bloat
    bloated_system = system_base + "\n\n" + "Please remember to be polite.\n" * 50
    b_bloat = ContextBundle(items=[ContextItem(type=ContextType.SYSTEM, content=bloated_system), ContextItem(type=ContextType.MESSAGE, content=query)])
    for i, d in enumerate(docs):
        md_doc = f"### Document {i}\n| Metadata | Info |\n|---|---|\n| Source | DB |\n\n{d}"
        b_bloat.items.append(ContextItem(type=ContextType.RETRIEVAL, content=md_doc, source=f"d{i}"))
        
    return [
        {"name": "Healthy", "bundle": b_healthy},
        {"name": "Mild Redundancy", "bundle": b_mild},
        {"name": "Severe Redundancy", "bundle": b_severe},
        {"name": "Bloated Formatting", "bundle": b_bloat}
    ]

def evaluate_with_groq(client, bundle: ContextBundle) -> str:
    prompt = ""
    for item in bundle.items:
        if item.type == ContextType.SYSTEM:
            prompt += f"[SYSTEM]: {item.content}\n"
        elif item.type == ContextType.MESSAGE:
            prompt += f"[USER]: {item.content}\n"
        elif item.type == ContextType.RETRIEVAL:
            prompt += f"[DOCUMENT]: {item.content}\n"
    return safe_generate(client, prompt)

def grade_response(client, query: str, true_answer: str, predicted_answer: str) -> int:
    prompt = f"""
    You are an expert grader.
    Query: {query}
    Ground Truth Answer: {true_answer}
    Predicted Answer: {predicted_answer}
    
    Rate the predicted answer from 0 to 5 based on how well it captures the ground truth.
    0 = Completely wrong or refused to answer
    5 = Perfect match
    
    Output ONLY the integer score (0, 1, 2, 3, 4, or 5).
    """
    res = safe_generate(client, prompt)
    try:
        # LLaMA sometimes outputs text around the number, so we extract just the digits
        digits = ''.join(filter(str.isdigit, res))
        if digits:
            score = int(digits[0])
            return max(0, min(5, score))
        return 0
    except Exception:
        return 0

def run_experiment():
    print("==================================================")
    print("ContextOps: Experiment 3 - Downstream Performance (Groq)")
    print("==================================================\n")
    
    if not HAS_GROQ:
        print("Error: 'groq' not installed.")
        return
        
    if not GROQ_API_KEY:
        print("Error: Set the GROQ_API_KEY environment variable.")
        return
        
    client = Groq(api_key=GROQ_API_KEY)
    
    qa_data = get_qa_data(num_samples=10)
    
    results = {
        "Healthy": {"chs": 0, "qa_score": 0},
        "Mild Redundancy": {"chs": 0, "qa_score": 0},
        "Severe Redundancy": {"chs": 0, "qa_score": 0},
        "Bloated Formatting": {"chs": 0, "qa_score": 0}
    }
    
    print(f"Evaluating {len(qa_data)} queries across 4 pipeline variants...\n")
    
    for i, data in enumerate(qa_data):
        print(f"Processing query {i+1}/{len(qa_data)}...")
        variants = construct_payloads(data["query"], data["docs"])
        
        for variant in variants:
            name = variant["name"]
            bundle = variant["bundle"]
            
            chs = analyze(bundle).score
            results[name]["chs"] += chs
            
            predicted = evaluate_with_groq(client, bundle)
            time.sleep(15) # Base sleep for Groq free tier limit
            
            score = grade_response(client, data["query"], data["answer"], predicted)
            time.sleep(15)
            
            results[name]["qa_score"] += score

    print("\n--- Final Correlation Results ---")
    print("Average over all queries:")
    print(f"{'Pipeline Variant':<20} | {'Avg CHS (0-100)':<15} | {'Avg QA Score (0-5)':<15}")
    print("-" * 55)
    
    for name, stats in results.items():
        avg_chs = stats["chs"] / len(qa_data)
        avg_qa = stats["qa_score"] / len(qa_data)
        print(f"{name:<20} | {avg_chs:<15.1f} | {avg_qa:<15.2f}")
        
    print("\nExpected Outcome: As Avg CHS drops, the Avg QA Score should also drop, proving structural health impacts output quality.")

if __name__ == "__main__":
    run_experiment()
