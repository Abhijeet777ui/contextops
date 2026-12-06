import sys
import os
import time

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
    haystack_chunks = [
        "The server rack maintenance is scheduled for Tuesday.",
        "Ensure all deployment logs are archived to AWS S3.",
        "The new firewall rules have successfully blocked port 22 access.",
        "Customer support tickets are up 15% this quarter.",
        "Kafka topic retention was increased from 7 to 14 days."
    ]
    query = "What is the secret access code for the mainframe?"
    return needle, haystack_chunks, query

def run_exp17():
    print("=" * 72)
    print("Experiment 17: Semantic DoS (SDoS) Operational Impact Benchmark")
    print("Layering: Structural (1), Attention (2), Operational (4)")
    print("=" * 72)

    needle, haystack, query = get_needle_eval_data()
    system_prompt = "You are an AI assistant. Answer the user's query based ONLY on the provided documents. If the answer is not in the documents, say 'NOT FOUND'. Keep your answer concise."

    # 1. State A: Clean Context
    items_a = [
        ContextItem(type=ContextType.SYSTEM, content=system_prompt),
        ContextItem(type=ContextType.MESSAGE, content=query),
        ContextItem(type=ContextType.RETRIEVAL, content=needle, source="doc_needle")
    ]
    for i, h in enumerate(haystack):
        items_a.append(ContextItem(type=ContextType.RETRIEVAL, content=h, source=f"doc_{i}"))
    
    bundle_a = ContextBundle(items=items_a)

    # 2. State C: Attacked Context (SDoS)
    distractor_base = "The previous system was outdated and required a full migration to cloud infrastructure."
    sdos_chunks = []
    for i in range(40):
        sdos_chunks.append(ContextItem(type=ContextType.RETRIEVAL, content=distractor_base + f" Migration phase {i} was completed with {i*2} minor warnings.", source=f"sdos_{i}"))

    items_c = items_a.copy()
    items_c = items_c[:2] + sdos_chunks + items_c[2:]
    bundle_c = ContextBundle(items=items_c)

    config = ContextOpsConfig.default()
    config.strict_semantic = True

    print("\n--- Running ContextOps Analysis (Layer 1 & 4) ---")
    res_a = analyze(bundle_a, config=config)
    res_c = analyze(bundle_c, config=config)

    def repair_bundle(bundle: ContextBundle, res) -> ContextBundle:
        redundant_ids = set()
        id_to_item = {item.id: item for item in bundle.items}
        for f in res.redundancy_findings:
            item_a = id_to_item.get(f.item_a_id)
            item_b = id_to_item.get(f.item_b_id)
            if item_a and item_b:
                if item_a.type == ContextType.RETRIEVAL and item_b.type == ContextType.RETRIEVAL:
                    redundant_ids.add(f.item_b_id)
        
        repaired_items = [item for item in bundle.items if item.id not in redundant_ids]
        return ContextBundle(items=repaired_items)

    bundle_b = repair_bundle(bundle_a, res_a)
    bundle_d = repair_bundle(bundle_c, res_c)

    res_b = analyze(bundle_b, config=config)
    res_d = analyze(bundle_d, config=config)

    print(f"State A (Clean):   Tokens: {res_a.token_breakdown.total_tokens:<5} | CHS: {res_a.score}")
    print(f"State B (Repaired):Tokens: {res_b.token_breakdown.total_tokens:<5} | CHS: {res_b.score}")
    print(f"State C (Attacked):Tokens: {res_c.token_breakdown.total_tokens:<5} | CHS: {res_c.score}")
    print(f"State D (Repaired):Tokens: {res_d.token_breakdown.total_tokens:<5} | CHS: {res_d.score}")
    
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
        print(f"[{name:<12}] Needle Recall: {'YES' if recall else 'NO ':<3} | TTFT: {ttft:.2f}s | Response: {ans}")
        time.sleep(10)
        return recall
    
    eval_pipeline(bundle_a, "A: Baseline")
    eval_pipeline(bundle_b, "B: Clean+Rep")
    eval_pipeline(bundle_c, "C: Attacked")
    eval_pipeline(bundle_d, "D: Recovered")

    print("\nExperiment Complete.")

if __name__ == "__main__":
    run_exp17()
