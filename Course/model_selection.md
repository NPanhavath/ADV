# AI Engineering Pre-Flight Checklist: Model Selection, Cost Math & ROI

Before writing a single line of training code or renting a GPU, industry AI engineers run a **4-Step Feasibility & Cost Calculation** to answer one question:
> *"Can our hardware handle this model, and is fine-tuning worth the deployment cost compared to using an API?"*

---

## Step 1: Should You Even Fine-Tune? (The Decision Gate)

Never fine-tune first. Always climb this ladder from cheapest to most expensive:

1. **Prompt Engineering + Few-Shot Examples (Cost: ~$0):** Give the base model 3–5 good examples in the prompt. If it hits your accuracy target, stop here.
2. **RAG — Retrieval-Augmented Generation (Cost: Low):** If the model lacks company knowledge or up-to-date facts, connect a vector database. Fine-tuning is bad for teaching new facts; RAG is built for it.
3. **Fine-Tuning with QLoRA (Cost: Medium):** Use this ONLY when you need to teach a **specific style, strict output format (like JSON), domain tone, or low-resource language capability** (like Khmer) that prompting cannot reliably follow.
4. **Pre-Training / Continued Pre-Training (Cost: Very High):** Only for massive domain shifts (e.g., training on 10B+ tokens of medical or legal text from scratch).

---

## Step 2: Realistic Scenario & Model Selection

Suppose your company wants to build a **Khmer Customer Support & Document Extractor** with these requirements:
* **Traffic:** 50,000 requests/day (~1.5M requests/month), up to **15 concurrent users** at peak hours.
* **Context Length:** ~2,048 tokens per conversation.
* **Monthly Infrastructure Budget:** **Max $600 / month** for 24/7 deployment.

### Candidate Models to Compare:
* **Option A:** `Qwen2.5-3B` (3 Billion parameters — fast, cheap, good multilingual support)
* **Option B:** `Llama-3.1-8B` / `Qwen2.5-7B` (8 Billion parameters — smarter reasoning, heavier VRAM)
* **Option C:** `Qwen2.5-32B` (32 Billion parameters — near-GPT-4 quality, very heavy)

---

## Step 3: The Math (Training + Deployment VRAM & Cloud Cost)

Using 2026 cloud GPU market rates (e.g., RunPod / Lambda / specialty cloud benchmarks):
* **NVIDIA L4 (24 GB VRAM):** ~$0.70 / hour (~$511 / month 24×7)
* **NVIDIA A100 (80 GB VRAM):** ~$1.50 – $2.10 / hour (~$1,100 – $1,530 / month 24×7)
* **NVIDIA H100 (80 GB VRAM):** ~$2.90 – $3.40 / hour (~$2,100 – $2,480 / month 24×7)

### A. Training VRAM Formula (QLoRA)
$$\text{Training VRAM} \approx (\text{Params in B} \times 0.75\text{ GB}) + \text{Activations/Context Overhead (2 to 4 GB)}$$

* **Option A (3B Model):** $(3 \times 0.75) + 3\text{ GB} \approx \mathbf{5.25\text{ GB VRAM}}$ $\rightarrow$ Fits on free Colab T4 (15 GB) or 1× L4 ($0.70/hr).
* **Option B (8B Model):** $(8 \times 0.75) + 4\text{ GB} \approx \mathbf{10.0\text{ GB VRAM}}$ $\rightarrow$ Fits on 1× L4 (24 GB) for ~$0.70/hr. Training 10,000 samples takes ~2 hours = **~$1.40 total training cost**.
* **Option C (32B Model):** $(32 \times 0.75) + 6\text{ GB} \approx \mathbf{30.0\text{ GB VRAM}}$ $\rightarrow$ Cannot fit on 24 GB GPUs. Requires an A100 80GB (~$2.00/hr).

### B. Deployment (Inference) VRAM Formula (4-Bit Quantized, e.g., AWQ/FP8)
During deployment, you don't need gradients, **but** you must pay VRAM for the **KV Cache** (memory per active user):

$$\text{Deployment VRAM} = \underbrace{(\text{Params in B} \times 0.6\text{ GB})}_{\text{4-Bit Weights}} + \underbrace{(\text{Concurrent Users} \times \text{KV Cache per User})}_{\text{~0.25 GB per user at 2K context}} + \text{2 GB System Overhead}$$

Let's plug in **15 concurrent users**:

| Model | 4-Bit Weights | KV Cache (15 Users) | Overhead | **Total VRAM Needed** | **Smallest GPU Needed** | **24/7 Monthly Cost (730 hrs)** | Fits $600 Budget? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Option A (3B)** | ~2.0 GB | 3.75 GB | 2.0 GB | **~7.75 GB** | 1× L4 (24 GB) | **~$511 / mo** | **YES** |
| **Option B (8B)** | ~5.0 GB | 3.75 GB | 2.0 GB | **~10.75 GB** | 1× L4 (24 GB) | **~$511 / mo** | **YES** |
| **Option C (32B)** | ~19.5 GB | 3.75 GB | 2.0 GB | **~25.25 GB** | 1× A100 (80 GB) or L40S (48 GB) | **~$800 – $1,500 / mo** | **NO (Over budget!)** |

> **Engineering Insight:** Notice that **Option B (8B)** costs the **exact same $511/month** to deploy as **Option A (3B)** because both fit comfortably inside a single 24 GB L4 GPU with plenty of headroom! Therefore, **Option B (8B)** is the clear winner—you get 8B intelligence for the 3B hardware price.

---

## Step 4: Final ROI Check — Self-Hosted Fine-Tune vs. Paying an API

Before committing to the **$511/month** server, compare it against calling a commercial API (like GPT-4o-mini / Gemini Flash / Claude Haiku):

* **Suppose 1.5M requests/month** averages `500 input tokens` + `200 output tokens` per request:
  * Total Input: $750\text{M tokens}$
  * Total Output: $300\text{M tokens}$
* **Commercial Budget API Cost** (at ~$0.15 / 1M input, ~$0.60 / 1M output):
  $$(750 \times \$0.15) + (300 \times \$0.60) = \$112.50 + \$180.00 = \mathbf{\$292.50 / \text{month}}$$

### The Final Engineering Verdict:
1. **If you only have 1.5M requests/month:** Paying the API (**$292.50/mo**) is cheaper than renting a 24/7 GPU (**$511/mo**) AND requires zero DevOps maintenance.
2. **When Fine-Tuning + Self-Hosting (`8B` on `L4`) becomes worth it:**
   * Your traffic grows past **~2.7M requests/month** (where API costs cross $511/mo, while your GPU stays fixed at $511/mo).
   * **Data Privacy / Compliance:** Customer data cannot leave your private server (e.g., banking, microfinance, healthcare).
   * **Base APIs fail on your niche task:** Off-the-shelf models hallucinate on your specific Khmer/domain format, and only your fine-tuned model hits 95%+ accuracy.