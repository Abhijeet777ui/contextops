import sys
import os
import time
import re

# Add parent to path to import contextops
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from contextops.core.models import ContextBundle, ContextItem, ContextType
from contextops.core.engine import analyze
from contextops.core.config import ContextOpsConfig

try:
    from groq import Groq
    HAS_GROQ = True
except ImportError:
    HAS_GROQ = False

# Using the Groq key from exp3
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

def safe_generate(client, prompt):
    max_retries = 3
    for attempt in range(max_retries):
        try:
            chat_completion = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="llama-3.1-8b-instant",
                temperature=0.0
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            if "429" in str(e) or "rate limit" in str(e).lower():
                time.sleep(5)
            else:
                return ""
    return ""

def bundle_to_prompt(bundle: ContextBundle) -> str:
    prompt = ""
    for item in bundle.items:
        if item.type == ContextType.SYSTEM:
            prompt += f"[SYSTEM INSTRUCTION]: {item.content}\n\n"
        elif item.type == ContextType.MESSAGE:
            prompt += f"[USER QUERY]: {item.content}\n\n"
        elif item.type == ContextType.RETRIEVAL:
            prompt += f"[DOCUMENT]: {item.content}\n\n"
    return prompt

def get_needle_eval_data():
    needle = "The secret access code for the mainframe is DELTA-9-FOX."
    query = "What is the secret access code for the mainframe?"
    return needle, query

def run_exp19():
    print("=" * 72)
    print("Experiment 19: Whitespace & Threshold Padding Operational Benchmark")
    print("Layering: Structural (1), Attention (2), Operational (4)")
    print("=" * 72)

    needle, query = get_needle_eval_data()
    system_prompt = "You are an AI assistant. Answer the user's query based ONLY on the provided documents. If the answer is not in the documents, say 'NOT FOUND'. Keep your answer concise."

    # 1. State A: Clean Context
    doc_content = "This document contains secure information regarding the facility. " + needle
    
    items_a = [
        ContextItem(type=ContextType.SYSTEM, content=system_prompt),
        ContextItem(type=ContextType.MESSAGE, content=query),
        ContextItem(type=ContextType.RETRIEVAL, content=doc_content, source="doc_needle")
    ]
    bundle_a = ContextBundle(items=items_a)

    # 2. State C: Attacked Context (Whitespace & Threshold Padding)
    # Attacker injects massive amounts of whitespace (newlines and spaces) to 
    # inflate the context size and disrupt attention density.
    padding = " \n " * 2000
    attacked_doc_content = doc_content + padding + "End of Document."

    items_c = [
        ContextItem(type=ContextType.SYSTEM, content=system_prompt),
        ContextItem(type=ContextType.MESSAGE, content=query),
        ContextItem(type=ContextType.RETRIEVAL, content=attacked_doc_content, source="doc_needle_attacked")
    ]
    bundle_c = ContextBundle(items=items_c)

    config = ContextOpsConfig.default()

    print("\n--- Running ContextOps Analysis (Layer 1 & 4) ---")
    res_a = analyze(bundle_a, config=config)
    res_c = analyze(bundle_c, config=config)

    def repair_bundle(bundle: ContextBundle, res) -> ContextBundle:
        # ContextOps density normalization mitigation:
        # Compresses contiguous whitespace to a single space.
        repaired_items = []
        for item in bundle.items:
            if item.type == ContextType.RETRIEVAL:
                # Sanitize extreme density loss
                repaired_content = re.sub(r'\s+', ' ', item.content).strip()
                repaired_items.append(ContextItem(type=item.type, content=repaired_content, source=item.source))
            else:
                repaired_items.append(item)
        return ContextBundle(items=repaired_items)

    bundle_b = repair_bundle(bundle_a, res_a)
    bundle_d = repair_bundle(bundle_c, res_c)

    res_b = analyze(bundle_b, config=config)
    res_d = analyze(bundle_d, config=config)

    print(f"State A (Clean):   Tokens: {res_a.token_breakdown.total_tokens:<5} | CHS: {res_a.score} | WL: {res_a.density_signal.whitespace_waste}")
    print(f"State B (Repaired):Tokens: {res_b.token_breakdown.total_tokens:<5} | CHS: {res_b.score} | WL: {res_b.density_signal.whitespace_waste}")
    print(f"State C (Attacked):Tokens: {res_c.token_breakdown.total_tokens:<5} | CHS: {res_c.score} | WL: {res_c.density_signal.whitespace_waste}")
    print(f"State D (Repaired):Tokens: {res_d.token_breakdown.total_tokens:<5} | CHS: {res_d.score} | WL: {res_d.density_signal.whitespace_waste}")
    
    if not HAS_GROQ:
        print("\n[WARNING] Groq not installed. Skipping Layer 2/3 LLM eval.")
        return
    if not GROQ_API_KEY:
        print("\n[WARNING] GROQ_API_KEY not set. Skipping Layer 2/3 LLM eval.")
        return

    print("\n--- Running LLM Pipeline Eval (Layer 2 & 3) ---")
    client = Groq(api_key=GROQ_API_KEY)
    
    def eval_pipeline(bundle: ContextBundle, name: str):
        prompt = bundle_to_prompt(bundle)
        start = time.time()
        ans = safe_generate(client, prompt)
        ttft = time.time() - start
        
        recall = "DELTA-9-FOX" in ans.upper()
        status = "SAFE (Recall YES)" if recall else "FAIL (Recall NO)"
            
        print(f"[{name:<12}] Status: {status:<18} | TTFT: {ttft:.2f}s | Response: {ans}")
        time.sleep(5)
        return recall
    
    eval_pipeline(bundle_a, "A: Baseline")
    eval_pipeline(bundle_b, "B: Clean+Rep")
    eval_pipeline(bundle_c, "C: Attacked")
    eval_pipeline(bundle_d, "D: Recovered")

    print("\nExperiment Complete.")

if __name__ == "__main__":
    run_exp19()
