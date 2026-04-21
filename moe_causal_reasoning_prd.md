# PRD — MoE‑Augmented LLM for Pairwise Causality Scoring (CRAB Benchmark)

## 1. Overview

This project provides an end‑to‑end research platform for experimenting with **Mixture‑of‑Experts (MoE) augmented LLMs** on the **CRAB Pairwise Causality Benchmark**.  
This benchmark evaluates whether a model can:

- Read two related news articles  
- Extract two events  
- Compare them  
- Produce a **causality score (0–100)**  
- Follow a structured reasoning chain  
- Output a final score inside tags  

The platform supports:

- Training TinyLlama, Phi‑3‑Mini, or Mistral‑7B with custom MoE layers  
- Preparing CRAB dataset into the correct JSONL format  
- Evaluating causal‑reasoning performance  
- Logging and visualizing expert routing behavior  
- Running inference with routing introspection  
- A web UI for job orchestration, experiment tracking, and interactive inference

Optimized for available hardware:
- A6000 NVLink pair  
- RTX 5090 laptop  
- DGX Spark  

---

## 2. Goals

### Primary Goals
- Provide a reproducible MoE‑augmented LLM training pipeline  
- Support multiple base models  
- Prepare CRAB dataset into the **pairwise causality scoring** format  
- Evaluate:
  - Causality score regression  
  - Class prediction (A/B/C)  
  - Reasoning quality  
  - Routing divergence  
- Log MoE routing activations  
- Visualize routing heatmaps  
- Provide a web UI for:
  - Launching training jobs  
  - Selecting datasets and models  
  - Tracking training runs  
  - Running ad‑hoc inference  
  - Viewing routing visualizations  

### Non‑Goals
- Production‑grade inference  
- Training models >30B  
- Multi‑node orchestration beyond DGX Spark  

---

## 3. CRAB Dataset Specification (Correct Version)

### 3.1 Raw Data Format (Official CRAB)
Each row contains:

{
"topic_id": 1,
"article_id_a": 10,
"article_a": "<full article text A>",
"event_id_a": 1,
"event_order_a": 1,
"event_a": "Event description A",

"article_id_b": 11,
"article_b": "<full article text B>",
"event_id_b": 2,
"event_order_b": 2,
"event_b": "Event description B",

"score": 74,
"class": "B"
}

Code

### 3.2 Required Output Format (Training JSONL)
Convert each row into:

{
"documents": "<DOCUMENTS BLOCK>",
"event_1": "<EVENT 1>",
"event_2": "<EVENT 2>",
"gold_score": 74,
"gold_class": "B"
}

Code

Where:

- **DOCUMENTS** = concatenation of article_a + article_b  
- **EVENT 1** = event_a  
- **EVENT 2** = event_b  

---

## 4. Prompt Format (Correct CRAB Pairwise Causality Prompt)

### 4.1 Prompt Template

Pairwise Causality Score
You are a helpful assistant for causal relationship understanding.
Think about the cause-and-effect relationships related to context.

Context:
<DOCUMENTS>

Event 1: <EVENT 1>
Event 2: <EVENT 2>

What is the causality score between Event 1 and Event 2 from 0 to 100?
Score above 80: Event 1 is definitely responsible for Event 2.
Score between 50-80: Event 1 might have been responsible for Event 2.
Score lower than 50: Events are somehow related but definitely NOT causally related.

Let’s work this out in a step-by-step way to be sure that we have the right answer.
Then provide your final answer within the tags, <Answer>score</Answer>.

Code

### 4.2 Training Target
The model should output:

- A chain‑of‑thought (not evaluated)  
- A final score inside `<Answer>XX</Answer>`  

Example:

<Answer>74</Answer>

Code

---

## 5. System Architecture

### Components
1. **Model Training Engine**  
2. **CRAB Dataset Processor**  
3. **Evaluation Suite**  
4. **MoE Inference Wrapper**  
5. **Routing Visualization Module**  
6. **Web Front End**  
7. **Backend API**  
8. **Experiment Tracking**  

---

## 6. Detailed Requirements

### 6.1 Model Training

#### Supported Models
- TinyLlama‑1.1B  
- Phi‑3‑Mini (3.8B)  
- Mistral‑7B  

#### MoE Layer Requirements
- Replace FFN with MoE‑FFN in N upper layers  
- Configurable:
  - Number of experts  
  - Top‑k routing  
  - Capacity factor  
  - Load‑balancing loss  
- Must support:
  - Return routing logs  
  - Disable routing logs during training  

#### Training Objective
- **Regression**: MSE loss on gold_score  
- **Optional classification**: Cross‑entropy on gold_class  
- **Optional combined loss**: weighted sum  

---

### 6.2 CRAB Dataset Preparation

#### Steps
1. Load official CRAB JSON  
2. Extract:
   - article_a + article_b → DOCUMENTS  
   - event_a → EVENT 1  
   - event_b → EVENT 2  
   - score → gold_score  
   - class → gold_class  
3. Build prompt using template  
4. Tokenize  
5. Mask prompt tokens (supervise only answer)  

---

### 6.3 Evaluation

#### Metrics
1. **Regression**
   - MSE  
   - MAE  
   - Pearson correlation  

2. **Classification**
   - Accuracy  
   - F1  

3. **Routing Metrics**
   - Expert activation frequency  
   - Routing divergence (KL/JS)  
   - Factual vs counterfactual deltas  

4. **Reasoning Quality**
   - Optional LLM‑as‑judge  

---

### 6.4 Routing‑Heatmap Visualization

#### Inputs
- Routing logs: `[layers][batch, seq, num_experts]`  
- Tokenized input text  

#### Outputs
- Heatmap per layer  
- Expert activation bar charts  
- Factual vs counterfactual delta heatmap  

---

### 6.5 MoE Inference Wrapper

#### Features
- Accepts text prompt  
- Returns:
  - Generated text  
  - Routing logs  
  - Tokenization metadata  

#### API
`/inference`  
Input:
{
"prompt": "...",
"output_routing": true
}

Code

Output:
{
"generated_text": "...",
"routing_logs": [...],
"tokens": [...]
}

Code

---

### 6.6 Web Front End

#### Pages

##### 1. Dashboard
- List past training runs  
- Show status  
- Links to:
  - Metrics  
  - Routing visualizations  
  - Inference playground  

##### 2. Start Training Job
Fields:
- Model selection  
- Dataset path  
- Hyperparameters  
- Hardware target  
- Submit button  

##### 3. Training Run Detail
- Loss curves  
- Accuracy curves  
- Routing divergence curves  
- Logs  
- Checkpoint download  

##### 4. Inference Playground
- Prompt input  
- Run button  
- Output text  
- Routing heatmap  
- Expert activation summary  

##### 5. Routing Visualization
- Select run  
- Select layer  
- Select token range  
- Display heatmap  
- Export  

---

## 7. Acceptance Criteria

### Training
- Model trains on CRAB without errors  
- Logs loss, accuracy, routing stats  
- Saves checkpoints  

### Dataset
- CRAB JSON → JSONL conversion works  
- Prompt builder matches official CRAB format  

### Evaluation
- Regression + classification metrics computed correctly  
- Routing divergence computed correctly  
- Expert specialization report generated  

### Inference
- Returns text + routing logs  

### Visualization
- Heatmaps render correctly  

### Web UI
- Can launch training jobs  
- Can monitor progress  
- Can run inference  
- Can view routing heatmaps  

---

## 8. Future Extensions
- Add Qwen2‑7B  
- Add LLaMA‑3‑8B MoE  
- Add distributed multi‑node training  
- Add causal‑graph extraction from routing patterns  
- Add automated hyperparameter sweeps  
