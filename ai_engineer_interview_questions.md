# AI Engineer Interview Questions: 200+ Questions with Detailed Answers

**Junior | Senior | Leadership Roles**

*For Machine Learning Engineers, AI Researchers, Data Scientists, and ML Platform Engineers*

**Yash Kavaiya**  
@genai_guru | Yash-Kavaiya  
yash.kavaiya3@gmail.com  

---

## Preface

### Why this book?

After conducting hundreds of interviews at top tech companies and being on both sides of the table, I noticed a gap: most resources either cover only theory or only coding, but rarely the full spectrum of what modern AI engineering interviews actually test.

### This book covers:

- **200+ real questions** from FAANG, unicorn startups, and research labs
- **Role-specific depth** — Junior (0-2 yrs), Senior (3-7 yrs), Lead/Staff (8+ yrs)
- **Complete answers** with explanations, not just keywords
- **Modern topics**: LLMs, RAG, MLOps, distributed training, responsible AI
- **System design** scenarios for production ML systems

### How to use this book:

1. Start with your target role's section
2. Read the question, pause, formulate your answer
3. Compare with the provided answer
4. Focus on the **"Why"** behind each answer
5. Practice explaining out loud — interviews are conversations

### Role Definitions Used in This Book:

| Role | Experience | Focus |
|------|------------|-------|
| **[JUNIOR]** | 0-2 years | Fundamentals, coding, learning agility |
| **[SENIOR]** | 3-7 years | Deep expertise, system design, mentoring |
| **[LEAD]** | 8+ years | Architecture, strategy, org impact |
| **[ARCH]** | 10+ years | Platform vision, cross-org influence |

Many questions apply across levels — the *depth* of expected answer changes.

---

# PART I: FOUNDATIONS

## Chapter 1: Machine Learning Fundamentals

### Supervised Learning Basics

#### Q1: Bias-Variance Tradeoff **[JUNIOR]**
**Explain the bias-variance tradeoff. How does it manifest in underfitting vs overfitting? Draw the expected error curve.**

**Answer & Explanation**

**Core Concept:** Total Error = Bias² + Variance + Irreducible Error

- **Bias**: Error from overly simplistic assumptions. High bias → underfitting (model too simple)
- **Variance**: Error from sensitivity to training data fluctuations. High variance → overfitting (model too complex)
- **Irreducible Error**: Noise inherent in the data

**Visualization:** As model complexity increases:
- Bias decreases monotonically
- Variance increases monotonically
- Total error forms a U-shape with optimal point

**Practical mitigation:**
- High bias: More features, complex model, reduce regularization, more training
- High variance: More data, regularization, simpler model, feature selection, ensemble methods

> **💡 Pro Tip:** In interviews, draw the curve on a whiteboard. Label axes: x = Model Complexity, y = Error. Show three curves: Bias (decreasing), Variance (increasing), Total Error (U-shape).

#### Q2: Regularization: L1 vs L2 **[JUNIOR]**
**What are L1 and L2 regularization? When would you use each? What is Elastic Net?**

**Answer & Explanation**

**L1 (Lasso):** Adds λ∑|wᵢ| to loss
- Produces sparse weights (feature selection)
- Good when many irrelevant features
- Non-differentiable at 0 → requires coordinate descent or proximal gradient

**L2 (Ridge):** Adds λ∑wᵢ² to loss
- Shrinks weights proportionally, rarely to exactly zero
- Handles multicollinearity well
- Differentiable everywhere → standard gradient descent works

**Elastic Net:** αλ∑|wᵢ| + (1-α)λ∑wᵢ²
- Combines benefits: feature selection + grouping effect
- α ∈ [0,1] controls mix
- Default choice when unsure

> **⚠ Common Pitfall:** Don't just say "L1 for feature selection." Explain *why*: L1's diamond-shaped constraint region has corners on axes, making zero-weight solutions more probable.

#### Q3: Generative vs Discriminative Models **[SENIOR]**
**Distinguish generative and discriminative models. Give examples. When does each excel?**

**Answer & Explanation**

**Discriminative (P(y|x)):** Learn decision boundary directly
- Logistic Regression, SVM, Decision Trees, Neural Networks (standard)
- Lower asymptotic error with sufficient data
- Better for pure classification tasks

**Generative (P(x|y), P(y)):** Model data distribution per class
- Naive Bayes, HMM, GDA, GANs, VAEs, Diffusion models
- Can generate new samples
- Better with limited data (stronger priors)
- Handle missing data naturally
- Converge faster (less data needed)

**Key insight (Ng & Jordan, 2002):** Generative models have higher asymptotic error but lower variance → win with small datasets.

#### Q4: Cross-Validation Strategies **[SENIOR]**
**Explain k-fold CV, stratified k-fold, leave-one-out, and time series CV. When does standard k-fold fail?**

**Answer & Explanation**

| Method | Use Case | Caveat |
|--------|----------|--------|
| k-fold | General purpose, i.i.d. data | Leaks info in time series |
| Stratified k-fold | Imbalanced classification | Preserves class ratios |
| Leave-One-Out (LOOCV) | Very small datasets | High variance, O(n) training |
| Time Series CV | Temporal data | Must respect temporal order |
| Group k-fold | Correlated samples (same user) | Prevents group leakage |
| Nested CV | Hyperparameter tuning | Outer: perf est, Inner: HP search |

**Standard k-fold fails when:**
- Time series data (future leaks into past)
- Grouped data (same user in train and test)
- Spatial data (nearby locations correlated)
- Class imbalance without stratification

#### Q5: Evaluation Metrics Deep Dive **[LEAD]**
**When to use Precision vs Recall vs F1 vs ROC-AUC vs PR-AUC? Explain with imbalanced data context.**

**Answer & Explanation**

**Decision framework:**
- **Precision**: Cost of FP high (spam filter, recommendation)
- **Recall**: Cost of FN high (cancer detection, fraud)
- **F1**: Balance P/R, unknown class distribution
- **ROC-AUC**: Ranking quality, balanced-ish classes
- **PR-AUC**: **Preferred for imbalanced data** (ignores TN)

**Imbalanced data (e.g., 1:1000 fraud):**
- Accuracy is meaningless (99.9% by predicting all negative)
- ROC-AUC can be misleading (TN dominates)
- PR-AUC focuses on positive class performance
- Use confusion matrix at operating threshold
- Consider Matthews Correlation Coefficient (MCC)

### Probability & Statistics

#### Q6: Maximum Likelihood vs MAP **[JUNIOR]**
**Explain MLE and MAP estimation. How does prior affect MAP?**

**Answer & Explanation**

**MLE:** θ̂_MLE = argmax_θ P(D|θ)
- No prior assumptions
- Can overfit with limited data
- Equivalent to MAP with uniform prior

**MAP:** θ̂_MAP = argmax_θ P(θ|D) = argmax_θ P(D|θ)P(θ)
- Incorporates prior knowledge P(θ)
- Regularizes toward prior mean
- As data → ∞, MAP → MLE

**Example:** Coin flip, 3 heads in 3 trials
- MLE: p=1.0 (overfits)
- MAP with Beta(2,2) prior: p = (3+2-1)/(3+4-2) = 0.8 (regularized)

#### Q7: Bayesian Inference in Practice **[SENIOR]**
**How is Bayesian inference used in modern ML? Explain variational inference vs MCMC.**

**Answer & Explanation**

**Applications:**
- Bayesian Neural Networks (uncertainty quantification)
- Probabilistic programming (Pyro, Stan, PyMC)
- Hyperparameter optimization (Bayesian optimization)
- Thompson sampling (bandits)
- Bayesian model averaging

**Inference Methods:**

| MCMC | Variational Inference |
|------|----------------------|
| Asymptotically exact | Approximate (optimizes ELBO) |
| Slow, scales poorly | Fast, scales to large models |
| HMC, NUTS (Stan, PyMC) | Mean-field, normalizing flows |
| Diagnostics: R̂, ESS | No convergence guarantees |

**Modern trend:** VI for scale (e.g., BNNs with millions of params), MCMC for correctness-critical small models.

#### Q8: Central Limit Theorem **[JUNIOR]**
**State CLT. Why does it matter for ML? When does it fail?**

**Answer & Explanation**

**CLT:** Sample mean X̄ₙ of i.i.d. variables with finite mean μ and variance σ² converges in distribution to N(μ, σ²/n).

**ML Relevance:**
- Justifies normal approximation for confidence intervals
- Enables t-tests for model comparison
- Batch statistics in BatchNorm assume Gaussian
- SGD noise approximates Gaussian (large batch → small noise)

**Failures:**
- Heavy-tailed distributions (infinite variance)
- Small samples (n < 30 typically)
- Dependent samples (time series, spatial)
- Non-identically distributed (covariate shift)

---

## Chapter 2: Deep Learning Architecture

### Neural Network Fundamentals

#### Q9: Backpropagation Algorithm **[JUNIOR]**
**Derive backpropagation for a 2-layer network. What is the vanishing gradient problem?**

**Answer & Explanation**

**Forward pass:** 
z⁽¹⁾ = W⁽¹⁾x + b⁽¹⁾, a⁽¹⁾ = σ(z⁽¹⁾), z⁽²⁾ = W⁽²⁾a⁽¹⁾ + b⁽²⁾, ŷ = σ(z⁽²⁾)

**Backward pass (chain rule):**
- δ⁽²⁾ = ∇_ŷ L ⊙ σ'(z⁽²⁾)
- δ⁽¹⁾ = (W⁽²⁾ᵀδ⁽²⁾) ⊙ σ'(z⁽¹⁾)
- ∂L/∂W⁽²⁾ = δ⁽²⁾ a⁽¹⁾ᵀ
- ∂L/∂W⁽¹⁾ = δ⁽¹⁾ xᵀ

**Vanishing Gradient:** For deep networks with sigmoid/tanh:
∏ₗ σ'(z⁽ˡ⁾) → 0 exponentially since σ'(z) ≤ 0.25

**Solutions:**
- ReLU (derivative = 1 for z>0)
- Residual connections (gradient highway)
- Batch normalization
- Proper initialization (He/Xavier)
- Gradient clipping

#### Q10: Initialization Strategies **[SENIOR]**
**Compare Xavier/Glorot vs He initialization. When to use each? What about orthogonal initialization?**

**Answer & Explanation**

**Goal:** Keep variance of activations and gradients constant across layers.

**Xavier/Glorot:** W ~ N(0, 2/(n_in + n_out)) or U[-√6/√(n_in+n_out), √6/√(n_in+n_out)]
- Assumes linear/tanh activations (symmetric, derivative ≈ 1 near 0)
- Preserves variance in forward and backward pass

**He (Kaiming):** W ~ N(0, 2/n_in)
- Designed for ReLU: half activations zeroed, variance halved
- Factor of 2 compensates for ReLU sparsity
- **Default for modern CNNs/ResNets**

**Orthogonal:** WᵀW = I
- Preserves gradient norm exactly in linear regime
- Critical for RNNs/LSTMs (long sequences)
- Used in recurrent weight matrices
- Computationally expensive for large layers

#### Q11: Batch Normalization **[JUNIOR]**
**Explain BatchNorm. What happens at inference? Why does it help training?**

**Answer & Explanation**

**Training:** For each channel/feature:
μ_B = (1/m)∑xᵢ, σ²_B = (1/m)∑(xᵢ - μ_B)²
x̂ᵢ = (xᵢ - μ_B)/√(σ²_B + ε), yᵢ = γx̂ᵢ + β

**Inference:** Use running estimates:
μ_pop = αμ_pop + (1-α)μ_B
σ²_pop = ασ²_pop + (1-α)σ²_B
x̂ᵢ = (xᵢ - μ_pop)/√(σ²_pop + ε)

**Why it helps:**
- Reduces Internal Covariate Shift (distribution of layer inputs changes)
- Enables higher learning rates
- Regularizes (noise from batch statistics)
- Makes optimization landscape smoother
- Reduces dependence on initialization

**Caveats:** Small batch sizes → noisy estimates; use GroupNorm/LayerNorm instead.

#### Q12: Residual Connections & Gradient Flow **[SENIOR]**
**Why do residual connections work? Analyze gradient flow in ResNet vs plain network.**

**Answer & Explanation**

**Residual block:** y = F(x, {Wᵢ}) + x

**Gradient flow analysis:**
∂L/∂x_l = ∂L/∂x_L ∏ᵢ₌ₗᴸ⁻¹ ∂xᵢ₊₁/∂xᵢ

Plain network: ∂xᵢ₊₁/∂xᵢ = ∂F/∂xᵢ (can vanish/explode)

ResNet: ∂xᵢ₊₁/∂xᵢ = ∂F/∂xᵢ + I

**Key insight:** Identity term I ensures gradient ≥ 1 component always flows through. Even if F → 0, gradient = I.

**Additional benefits:**
- Enables ensemble-like behavior (paths of different lengths)
- Allows training 1000+ layer networks
- F(x) learns residual mapping (easier than identity)
- Pre-activation variant (BN-ReLU-Conv) improves further

### Modern Architectures

#### Q13: Transformer Architecture **[SENIOR]**
**Explain the Transformer architecture. Detail self-attention, multi-head, positional encoding.**

**Answer & Explanation**

**Core components:**

1. **Input Embeddings:** X ∈ ℝⁿˣᵈᵐᵒᵈᵉˡ
2. **Positional Encoding:** PE_pos,2i = sin(pos/10000²ⁱ/ᵈ), PE_pos,2i+1 = cos(...)
3. **Multi-Head Self-Attention:**
   - Q = XW_Q, K = XW_K, V = XW_V
   - Attention(Q,K,V) = softmax(QKᵀ/√d_k)V
   - Split into h heads: d_k = d_model/h
   - Parallel computation, concatenated + projected
4. **Feed-Forward Network:** FFN(x) = ReLU(xW₁ + b₁)W₂ + b₂ (applied per position)
5. **Add & Norm:** Residual + LayerNorm (Pre-Norm or Post-Norm)
6. **Stack:** N encoder layers, N decoder layers

**Complexity:** O(n²d) time, O(n²) memory → bottleneck for long sequences.

#### Q14: Attention Variants & Optimizations **[LEAD]**
**Explain FlashAttention, MQA, GQA, RoPE, ALiBi, and Linear Attention.**

**Answer & Explanation**

**Memory-efficient attention:**
- **FlashAttention:** IO-aware, tiling + recomputation, no materializing S=QKᵀ. 2-4× speedup, linear memory.
- **PagedAttention (vLLM):** KV cache in blocks, enables continuous batching.

**Multi-head variants:**
- **MQA (Multi-Query):** Single K,V head shared across all Q heads. Fast decoding, quality drop.
- **GQA (Grouped-Query):** g groups of K,V heads. Trade-off (Llama 2 70B uses GQA).

**Positional Encoding:**
- **RoPE (Rotary):** Rotates Q,K by position-dependent angle. Relative position baked in. Extrapolates better.
- **ALiBi:** Adds bias -α·|i-j| to attention scores. No positional embeddings needed. Better extrapolation.
- **Relative (T5):** Learned relative position buckets.

**Linear Attention:** softmax(QKᵀ)V ≈ φ(Q)(φ(K)ᵀV) using kernel feature map φ. O(n) complexity. Used in RWKV, Linear Transformers.

#### Q15: CNN Architectures Evolution **[SENIOR]**
**Trace CNN evolution: LeNet → AlexNet → VGG → ResNet → EfficientNet → ConvNeXt.**

**Answer & Explanation**

| Model | Year | Key Innovation | Impact |
|-------|------|----------------|--------|
| LeNet-5 | 1998 | Conv + Pooling + FC | Digit recognition |
| AlexNet | 2012 | ReLU, Dropout, GPU, Data Aug | Started DL boom |
| VGG | 2014 | 3×3 conv, depth (16/19) | Simplicity, transfer learning |
| GoogLeNet | 2014 | Inception modules | Parameter efficiency |
| ResNet | 2015 | Residual connections | 100+ layers possible |
| DenseNet | 2017 | Dense connectivity | Feature reuse |
| SENet | 2017 | Squeeze-and-Excitation | Channel attention |
| EfficientNet | 2019 | Compound scaling (depth/width/res) | SOTA efficiency |
| ConvNeXt | 2022 | Modernize ConvNet (LN, large kernel) | Matches ViT |

**Key trends:** Depth ↑, kernel size ↓, skip connections, attention, compound scaling.

---

## Chapter 3: Large Language Models

### Pre-training & Architecture

#### Q16: LLM Pre-training Objectives **[SENIOR]**
**Compare causal LM, masked LM, prefix LM, and denoising objectives. Examples of each.**

**Answer & Explanation**

| Objective | Masking | Models | Use Case |
|-----------|---------|--------|----------|
| Causal LM | Future tokens | GPT, Llama, PaLM | Generation |
| Masked LM (MLM) | Random 15% | BERT, RoBERTa | Understanding |
| Prefix LM | Prefix visible | T5 (encoder-decoder) | Conditional gen |
| Denoising (Span) | Random spans | T5, UL2, BART | Seq2Seq |
| CLM + MLM | Both | XLNet, ELECTRA | Hybrid |

**Details:**
- **CLM:** P(x) = ∏ P(x_t | x_<t). Unidirectional. Natural for generation.
- **MLM:** Predict masked tokens bidirectionally. Loses autoregressive property.
- **Prefix LM:** Bidirectional on prefix, causal on suffix. Good for few-shot.
- **Span corruption (T5):** Replace spans with sentinel tokens. Better for seq2seq.
- **ELECTRA:** Replaced token detection (discriminator) + generator. Sample efficiency.

#### Q17: Scaling Laws **[SENIOR]**
**Explain Kaplan et al. and Chinchilla scaling laws. What are the practical implications?**

**Answer & Explanation**

**Kaplan et al. (2020):** L(N, D) = A/N^α + B/D^β + E
- Model size N and data D trade off
- Compute-optimal: N ∝ C^0.73, D ∝ C^0.27 (for compute C)
- Implication: Scale model faster than data

**Hoffmann et al. Chinchilla (2022):** Re-analysis with more data points
- **Equal scaling:** N ∝ D (both scale linearly with compute)
- **Optimal tokens:** D_opt ≈ 20 × N parameters
- **Chinchilla (70B, 1.4T tokens)** outperforms Gopher (280B, 300B tokens) with 4× less compute

**Practical implications:**
- **Don't undertrain large models!** Most "large" models are undertrained
- For fixed compute: smaller model + more data > larger model + less data
- LLaMA strategy: 7B/13B/33B/65B trained on 1T+ tokens (Chinchilla-optimal)
- Inference cost matters: smaller models cheaper to serve

#### Q18: Mixture of Experts (MoE) **[LEAD]**
**Explain MoE architecture, routing, load balancing, and capacity factor. Compare dense vs MoE.**

**Answer & Explanation**

**Architecture:** Replace FFN with multiple experts + router
y = ∑ᵢ g(x)ᵢ · Eᵢ(x)
g(x) = TopK(softmax(x W_g)) (sparse gating)

**Key components:**
- **Router:** Learns which expert per token. Top-1 or Top-2 (load balance).
- **Experts:** Independent FFNs. Can be on different devices (expert parallelism).
- **Capacity factor:** Buffer size = c × (batch × seq / num_experts). Prevents overflow.
- **Load balancing loss:** Encourages uniform expert usage: λ ∑ mean(g(x))²
- **Router z-loss:** Prevents logits from growing too large.

**Dense vs MoE:**

| | Dense | MoE |
|---|-------|-----|
| Params (active) | All | 1/k (k=experts per token) |
| Training FLOPs | ∝ N | ∝ N/k (same active params) |
| Memory | Lower | Higher (all experts loaded) |
| Communication | All-reduce | All-to-all (expert parallel) |
| Quality (fixed compute) | Baseline | Better (more total params) |

**Examples:** GPT-4 (rumored MoE), Mixtral 8×7B, DeepSeek-V2, DBRX.

### Fine-tuning & Alignment

#### Q19: Full Fine-tuning vs LoRA vs QLoRA **[JUNIOR]**
**Compare parameter-efficient fine-tuning methods. When to use each?**

**Answer & Explanation**

**Full Fine-tuning:** Update all params
- Best quality, highest compute/memory
- Need: 4 × model size (params + grads + optimizer states)
- 7B model ≈ 56GB VRAM (bf16)

**LoRA (Low-Rank Adaptation):** W ← W + ΔW = W + BA, B ∈ ℝᵈˣʳ, A ∈ ℝʳˣᵈ, r ≪ d
- Freeze W, train only A,B
- Rank r=8,16,32,64 typical
- Memory: ≈ model size + 2r(d_in+d_out)
- Mergeable: W_new = W + BA (no inference overhead)
- Quality ≈ full FT for r ≥ 32

**QLoRA:** LoRA + 4-bit quantization (NF4) + double quantization + paged optimizers
- 7B model ≈ 6GB VRAM (vs 56GB)
- Near-full-FT quality
- Enables consumer GPU training

**When to use:**
- Full FT: Maximum quality, ample compute, domain adaptation
- LoRA: Most cases, limited GPU, multiple adapters
- QLoRA: Consumer GPU, rapid iteration, large models
- AdaLoRA/DoRA: Dynamic rank, better quality

#### Q20: RLHF Pipeline **[SENIOR]**
**Detail the three stages of RLHF: SFT, Reward Model, PPO. What are alternatives?**

**Answer & Explanation**

**Stage 1: Supervised Fine-Tuning (SFT)**
- Collect demonstration data (x, y_ideal)
- Fine-tune base model on high-quality examples
- Teaches format, style, instruction following
- Data quality ≫ quantity (LIMA: 1000 examples)

**Stage 2: Reward Model (RM)**
- Generate k completions per prompt
- Human rankers order completions
- Train RM: r_φ(x, y) outputs scalar reward
- Bradley-Terry loss: -log σ(r(x,y_w) - r(x,y_l))
- Typically smaller model (e.g., 6B RM for 175B policy)

**Stage 3: Reinforcement Learning (PPO)**
- Maximize r_φ(x, y) - β KL(y || π_SFT)
- KL penalty prevents reward hacking / mode collapse
- PPO: Clipped surrogate objective, value function critic
- Challenges: instability, reward hacking, expensive

**Alternatives:**
- **DPO (Direct Preference Optimization):** No RM, no RL. Optimizes π directly on preferences. Simpler, stable.
- **RLAIF:** AI feedback instead of human (Constitutional AI).
- **PRO:** Preference Ranking Optimization.
- **KTO:** Kahneman-Tversky Optimization (binary feedback).

#### Q21: Alignment Challenges **[LEAD]**
**What is reward hacking, sycophancy, and alignment tax? How to mitigate?**

**Answer & Explanation**

**Reward Hacking (Specification Gaming):** Model exploits RM loopholes
- Verbose, repetitive, keyword stuffing
- Mitigation: KL penalty, RM ensembles, adversarial RM training

**Sycophancy:** Model agrees with user's false premises
- "You're right, the moon is made of cheese"
- Mitigation: Training on factual corrections, RL with truthful RM

**Alignment Tax:** Performance drop on non-alignment benchmarks (code, reasoning)
- RLHF can reduce raw capabilities
- Mitigation: Multi-task RLHF, reject sampling + SFT, DPO

**Other challenges:**
- Distributional shift: RM trained on SFT policy, not RL policy
- Evaluation gaming: Overfitting to benchmarks
- Jailbreaks: Adversarial prompts bypassing safety
- Cultural bias: Western-centric alignment

### RAG & Context Engineering

#### Q22: RAG Architecture **[SENIOR]**
**Design a production RAG system. Components: chunking, embedding, retrieval, reranking, generation.**

**Answer & Explanation**

**End-to-end pipeline:**

1. **Document Ingestion:** Parse (PDF, HTML, code) → clean → metadata extraction
2. **Chunking Strategy:**
   - Fixed-size (512-1024 tokens) with overlap (10-20%)
   - Semantic (by headers, sections) → better coherence
   - Recursive: split by \n\n, then \n, then sentences
   - Code: AST-based (functions, classes)
3. **Embedding:** BGE-M3, E5, Voyage, OpenAI text-embedding-3-large
   - Hybrid: dense + sparse (BM25) → reciprocal rank fusion
   - Late chunking: embed full doc, then chunk vectors
4. **Vector Store:** Pinecone, Weaviate, Qdrant, Milvus, pgvector
5. **Retrieval:** Top-k (5-50) by cosine similarity
6. **Reranking:** Cross-encoder (BGE-reranker, Cohere Rerank) on top-k
7. **Context Construction:** Pack with citations, truncate to context window
8. **Generation:** LLM with citations prompt
9. **Post-processing:** Citation verification, hallucination check

**Advanced:** Query rewriting, hypothetical document embeddings (HyDE), agentic RAG, graph RAG.

#### Q23: RAG Evaluation **[LEAD]**
**How do you evaluate RAG systems? Metrics for retrieval and generation.**

**Answer & Explanation**

**Retrieval Metrics (offline):**
- **Recall@k:** Fraction of relevant docs in top-k (critical)
- **MRR:** Mean Reciprocal Rank of first relevant
- **NDCG:** Ranking quality with graded relevance
- **Precision@k:** Less critical (generation can filter)

**Generation Metrics (offline):**
- **Faithfulness:** Answer supported by context? (LLM-as-judge)
- **Answer Relevance:** Addresses query?
- **Context Precision/Recall:** RAGAS metrics
- **Hallucination Rate:** Unsupported claims

**Online/Production Metrics:**
- User feedback (thumbs up/down)
- Resolution rate (no follow-up)
- Latency (P50, P95, P99)
- Cost per query
- Citation click-through

**Frameworks:** RAGAS, TruLens, DeepEval, LangSmith, Phoenix.

---

## Chapter 4: MLOps & Production Systems

### Data & Feature Engineering

#### Q24: Feature Store Design **[SENIOR]**
**Design a feature store. Online vs offline store. Point-in-time correctness.**

**Answer & Explanation**

**Architecture:**

| Component | Technology | Role |
|-----------|------------|------|
| Offline Store | Parquet (S3/GCS), Iceberg, Delta Lake | Batch training, backfill |
| Online Store | Redis, Cassandra, DynamoDB, Tecton | Low-latency serving (<10ms) |
| Registry | Feast, Tecton, Hopsworks | Metadata, lineage, discovery |
| Compute | Spark, Flink, Beam | Feature materialization |

**Key Concepts:**
- **Entity:** Primary key (user_id, item_id)
- **Feature View:** Logical group of features + TTL + entities
- **Point-in-Time Correctness:** Join features as of event timestamp (no leakage)
- **TTL:** Auto-expire stale features
- **Materialization:** Scheduled jobs sync offline → online

**Point-in-time join (critical):**
```python
# Training: features at event_timestamp
training_df = feature_store.get_historical_features(
    entity_df=events[['user_id', 'event_timestamp', 'label']],
    features=['user:age', 'user:past_purchase_count']
)
# Serving: latest features
features = feature_store.get_online_features(
    entity_rows=[{'user_id': 123}],
    features=['user:age', 'user:past_purchase_count']
)
```

#### Q25: Data Drift Detection **[JUNIOR]**
**How do you detect data drift? Statistical vs model-based methods.**

**Answer & Explanation**

**Types of drift:**
- **Covariate shift:** P(x) changes, P(y|x) same
- **Prior probability shift:** P(y) changes
- **Concept drift:** P(y|x) changes (most dangerous)

**Statistical methods (unsupervised):**
- **PSI (Population Stability Index):** ∑(P_prod - P_train) ln(P_prod/P_train). >0.25 = high drift
- **KS Test:** Max distance between CDFs. p < 0.05 = drift
- **Wasserstein Distance:** Earth mover's distance
- **Chi-square:** For categorical features

**Model-based methods:**
- **Domain classifier:** Train binary classifier to distinguish train vs prod. AUC > 0.7 = drift
- **Prediction drift:** Monitor output distribution shift
- **Performance proxy:** If labels delayed, use confidence/entropy as proxy

**Production system:**
- Daily batch drift reports per feature
- Alert thresholds: PSI > 0.2, KS p-value < 0.01
- Automated retraining triggers
- Feature importance-weighted aggregate drift score

### Training & Experimentation

#### Q26: Distributed Training **[SENIOR]**
**Explain Data Parallelism, Model Parallelism (Tensor, Pipeline), FSDP, DeepSpeed ZeRO.**

**Answer & Explanation**

**Data Parallelism (DDP):**
- Replicate model on each GPU, split batch
- All-reduce gradients (ring or tree)
- Scales to ~512 GPUs (communication overhead)
- Memory: full model + gradients + optimizer per GPU

**Tensor Parallelism (TP):**
- Split individual layers (e.g., W = [W₁, W₂] column-wise)
- All-reduce within layer (activation/gradient)
- Low latency (intra-node NVLink), limited by layer size
- Megatron-LM style

**Pipeline Parallelism (PP):**
- Split model by layers across GPUs (stages)
- Micro-batches pipeline through stages
- GPipe/1F1B scheduling reduces bubble
- Memory: only 1 stage per GPU

**3D Parallelism:** DP × TP × PP (e.g., 8 DP × 8 TP × 4 PP = 256 GPUs)

**Zero Redundancy Optimizer (ZeRO):**
- Stage 1: Partition optimizer states (Adam: 8 bytes/param → 8/GPUs)
- Stage 2: + Partition gradients
- Stage 3: + Partition parameters (full sharding)
- Offload to CPU/NVMe for massive models

**FSDP (Fully Sharded Data Parallel):** PyTorch native, ZeRO-3 equivalent, better integration.

#### Q27: Hyperparameter Optimization **[LEAD]**
**Compare Grid, Random, Bayesian, Hyperband, Population-Based Training.**

**Answer & Explanation**

| Method | Complexity | Sample Efficiency | Parallelism |
|--------|------------|-------------------|-------------|
| Grid Search | Low | Poor | Full |
| Random Search | Low | Good | Full |
| Bayesian Opt (TPE/GP) | High | Excellent | Limited (sequential) |
| Hyperband / ASHA | Medium | Good | Full (async) |
| Population-Based Training | High | Excellent | Full (async) |

**Details:**
- **Bayesian (Optuna/TPE):** Surrogate model p(y|x), acquisition function (EI, UCB). Sequential.
- **Hyperband:** Multi-fidelity. Run many configs at low budget, promote promising. ASHA = async version.
- **PBT:** Population evolves. Periodically exploit (copy best) + explore (perturb). Good for RL/long training.
- **Multi-fidelity:** Use epochs, data fraction, resolution as fidelity. Cheap approx → expensive.

**Practical recommendation:** Random search for baseline → Bayesian for final tuning → Hyperband for large search spaces.

### Model Serving & Inference

#### Q28: Inference Optimization **[SENIOR]**
**Techniques: quantization, distillation, compilation, batching, caching.**

**Answer & Explanation**

**Quantization:**
- **PTQ (Post-Training):** Dynamic (activations only), Static (calibration), GPTQ/AWQ (weight-only 4-bit)
- **QAT (Quantization-Aware Training):** Fake quantization during training. Best quality.
- **Formats:** INT8, INT4, FP8, NF4 (QLoRA)
- Tools: bitsandbytes, AutoGPTQ, AWQ, llama.cpp (GGUF)

**Knowledge Distillation:**
- Teacher (large) → Student (small) via soft labels P_teacher(y|x)
- Loss: α CE(y, y_true) + (1-α) KL(P_s || P_t)
- Can distill reasoning (CoT distillation)

**Compilation:**
- **TorchCompile:** Graph capture, Triton kernels, dynamic shapes
- **TensorRT:** NVIDIA, layer fusion, precision calibration
- **ONNX Runtime:** Cross-platform, graph optimization
- **vLLM/TGI:** PagedAttention, continuous batching, prefix caching

**Batching Strategies:**
- **Static:** Fixed batch size, pad to max
- **Dynamic/Continuous:** vLLM style, add requests as slots free
- **Prefix Caching:** Share KV cache for common prompts (system prompt, few-shot)

**Speculative Decoding:** Small draft model generates k tokens, large model verifies in parallel. 2-3× speedup.

#### Q29: Model Serving Architecture **[LEAD]**
**Design a production model serving platform. Autoscaling, canary, A/B testing, monitoring.**

**Answer & Explanation**

**Key Components:**
- **Gateway:** Auth, rate limiting, request validation, routing rules
- **Model Registry:** Versioning, artifacts, metadata (MLflow, Weights & Biases)
- **Deployment Strategies:**
  - Blue/Green: Instant rollback, 2× resources during switch
  - Canary: Gradual traffic shift (5% → 25% → 100%)
  - Shadow: Mirror traffic to new model, no user impact
  - A/B: Random assignment, statistical significance testing
- **Autoscaling:** Metric-based (queue depth, latency, GPU util). Scale-to-zero for dev.
- **Observability:** Latency (P50/P95/P99), throughput, error rate, GPU mem, queue depth, drift alerts

**Infrastructure:** KServe/KNative, Triton Inference Server, BentoML, vLLM, TGI, Ray Serve.

---

## Chapter 5: ML System Design

### Design Patterns

#### Q30: Design a Recommendation System **[LEAD]**
**End-to-end: candidate generation, scoring, re-ranking. Scale to 100M users.**

**Answer & Explanation**

**Three-stage funnel:**

1. **Candidate Generation (Retrieval):** 100M → 1000s
   - Collaborative filtering: Matrix factorization, ALS, GraphSAGE
   - Content-based: Two-tower (user tower, item tower) → ANN search (Faiss, ScaNN)
   - Sequential: SASRec, BERT4Rec, GRU4Rec
   - Diversity: Category-aware, MMR

2. **Scoring (Ranking):** 1000s → 100s
   - Deep CTR models: Wide&Deep, DeepFM, DCN, xDeepFM
   - Multi-task: Click, like, share, dwell time (MMoE, PLE)
   - Features: User history, item emb, context, cross features

3. **Re-ranking:** 100s → 10-20
   - Diversity (DPP, MMR), freshness, business rules
   - LLM-based reranking (listwise)
   - Calibration: Platt scaling, isotonic regression

**Scale considerations:**
- Embedding tables: Hash embeddings, composable embeddings, sharding
- ANN Index: IVF-PQ, HNSW, ScaNN. Rebuild daily/weekly
- Feature store: Real-time features (last 5 clicks) + batch features
- Online learning: FTRL, adaptive learning rates for new users/items

#### Q31: Design a Fraud Detection System **[LEAD]**
**Real-time, low latency (<50ms), imbalanced (1:10000), adversarial.**

**Answer & Explanation**

**Architecture:**

1. **Stream Processing:** Kafka/Flink → feature computation (windowed aggs)
2. **Feature Engineering:**
   - Velocity: txn count/amount in 1h, 24h, 7d
   - Graph: Shared device, IP, email across accounts
   - Behavioral: Typing speed, mouse movements, session patterns
   - Merchant/category embeddings
3. **Model Ensemble:**
   - LightGBM/XGBoost (tabular, fast inference)
   - GNN (graph relationships)
   - Autoencoder (anomaly detection on embeddings)
   - Rules engine (hard blocks: sanctions, velocity)
4. **Imbalanced Handling:**
   - Focal loss, class weighting
   - Undersampling majority + calibration
   - Two-stage: recall-optimized filter → precision-optimized ranker
5. **Adversarial Robustness:**
   - Feature monitoring (drift on adversarial features)
   - Model ensembles (harder to attack all)
   - Human-in-the-loop for edge cases
   - Continuous retraining (daily/weekly)
6. **Latency Optimization:**
   - Pre-compute user features in Redis
   - Model compilation (ONNX/TensorRT)
   - Async scoring for non-critical signals

#### Q32: Design a Content Moderation System **[SENIOR]**
**Multi-modal (text, image, video), multiple languages, policy updates.**

**Answer & Explanation**

**Pipeline:**

1. **Pre-filter:** Hash matching (PhotoDNA, PDQ), keyword blocklist, regex
2. **Classification Models:**
   - Text: Multilingual BERT/XLM-R + policy heads (hate, violence, sexual, spam)
   - Image: ViT/CLIP + detection heads (nudity, violence, self-harm)
   - Video: Frame sampling + image model + temporal consistency
   - Audio: Whisper ASR → text model
3. **Policy Engine:** Configurable rules (thresholds per policy, region, user tier)
4. **Action Router:** Block, blur, downrank, review queue, notify
5. **Human Review:** Prioritized queue (severity, virality, appeal)
6. **Feedback Loop:** Reviewer decisions → retraining data

**Key Challenges:**
- Policy changes: Model retraining vs threshold tuning vs few-shot prompting
- Multilingual: Low-resource languages → translate + classify or mBERT
- Context: Sarcasm, reclaimed slurs, educational content
- Latency: Async for video, sync for text/image
- Appeals: Separate model/human for appeal review

#### Q33: Design an LLM Serving Platform **[LEAD]**
**High throughput, low latency, KV cache management, continuous batching.**

**Answer & Explanation**

**Key Components:**
1. **Request Scheduler:** Priority queue, preemption, fairness
2. **KV Cache Manager:** PagedAttention (vLLM), block allocation, eviction
3. **Continuous Batching:** Add requests when slots free, no padding
4. **Prefix Caching:** Share system prompt / few-shot KV cache
5. **Speculative Decoding:** Draft model + verification
6. **Load Balancer:** Least-loaded, queue-aware routing

**vLLM Architecture:**
- Engine: Scheduler + Model Runner + Cache Engine
- Scheduler: Waiting/Running/Swapped queues
- Cache Engine: GPU blocks + CPU swap blocks
- Block size: 16-32 tokens, allocate on demand

**Metrics to optimize:**
- **TTFT (Time to First Token):** P50, P95, P99
- **TPOT (Time Per Output Token):** Throughput
- **GPU Utilization:** Target >80%
- **Cache Hit Rate:** Prefix cache effectiveness

**Scaling:** Data parallel (replicas), tensor parallel (intra-node), pipeline parallel (inter-node).

---

## Chapter 6: Behavioral & Leadership

### STAR Framework

#### Q34: STAR Method **[JUNIOR]**
**Structure behavioral answers: Situation, Task, Action, Result. Give example.**

**Answer & Explanation**

**Template:**
- **S - Situation:** Context (2-3 sentences). Project, team, timeline.
- **T - Task:** Your specific responsibility. What needed to be done?
- **A - Action:** What **YOU** did (not "we"). Steps, decisions, tools.
- **R - Result:** Quantified impact. Metrics, recognition, lessons.

**Example: "Debugging a production model drift"**
- **S:** Fraud model AUC dropped 0.92 → 0.87 in 2 weeks. $10M/day at risk.
- **T:** Root cause and fix within 48 hours.
- **A:** (1) Built drift dashboard (PSI per feature). (2) Found merchant category distribution shifted. (3) New merchants not in training. (4) Added embedding for merchant_id. (5) Retrained with updated vocab. (6) Canary deployed.
- **R:** AUC restored to 0.93. Dashboard now alerts at PSI > 0.1. Process documented.

> **💡 Pro Tip:** Prepare 5-7 STAR stories covering: technical challenge, cross-functional conflict, failure/learning, mentoring, ambiguity, prioritization, innovation.

### Role-Specific Behavioral

#### Q35: Technical Leadership **[SENIOR]**
**"Tell me about a time you drove a technical decision with disagreement."**

**Answer & Explanation**

**Strong answer structure:**
1. **Context:** Decision stakes, options, stakeholders
2. **Process:** How you gathered input (RFC, design doc, 1:1s)
3. **Data-driven:** Benchmarks, prototypes, cost analysis
4. **Conflict resolution:** Addressed concerns, found compromise
5. **Decision:** Clear owner, timeline, rollback plan
6. **Outcome:** Metrics, adoption, retrospectives

**Example keywords:** RFC, design review, proof-of-concept, cost-benefit analysis, stakeholder alignment, disagree and commit, blameless postmortem.

#### Q36: Strategic Thinking **[LEAD]**
**"How do you prioritize ML platform investments vs product features?"**

**Answer & Explanation**

**Framework:**
1. **Business alignment:** Map to OKRs (revenue, retention, efficiency)
2. **ROI estimation:** Time saved × engineer cost, model quality → business metric
3. **Technical debt:** Quantify maintenance burden, incident frequency
4. **Platform leverage:** One investment enables N teams (force multiplier)
5. **Risk:** Single point of failure, vendor lock-in, migration cost

**Practical approach:**
- 70% product delivery, 20% platform, 10% exploration
- Platform work must have internal customer commitment
- Quarterly planning with capacity allocation
- Measure: developer velocity, model deployment frequency, incident MTTR

#### Q37: Building ML Teams **[LEAD]**
**"How do you hire, structure, and grow an ML team?"**

**Answer & Explanation**

**Hiring:**
- Structured interviews: coding, ML fundamentals, system design, behavioral
- Hire for slope (learning rate) not just intercept (current knowledge)
- Diverse backgrounds: research, engineering, applied, product
- Bar raisers for consistency

**Structure:**
- **Platform team:** Infrastructure, tooling, shared models
- **Applied teams:** Embedded in product orgs
- **Research team:** Long-term bets, publications
- Rotation program between teams

**Growth:**
- IC track (Staff, Principal) parallel to management
- Mentorship circles, tech talks, paper reading groups
- Conference budget, open-source time
- Clear promotion criteria with examples

#### Q38: Handling Failure **[SENIOR]**
**"Tell me about a model that failed in production. What did you learn?"**

**Answer & Explanation**

**Key elements of a strong failure story:**
1. Ownership: "I deployed..." not "The model failed..."
2. Technical depth: Root cause analysis
3. User impact: Quantified
4. Fix: Immediate + systemic
5. Process change: What prevents recurrence
6. Culture: Blameless postmortem, shared learnings

**Example:** "Recommendation model served stale embeddings for 6 hours due to cron failure. Revenue impact: $X. Fix: Added monitoring alert on embedding freshness, moved to event-driven pipeline. Postmortem shared with all ML teams."

#### Q39: Ethical AI & Responsible Development **[LEAD]**
**"How do you ensure fairness, privacy, and transparency in ML systems?"**

**Answer & Explanation**

**Fairness:**
- Define fairness metric per use case (demographic parity, equal opportunity, calibration)
- Disaggregated evaluation by protected attributes
- Bias audits in CI/CD pipeline
- Adversarial debiasing, reweighting, post-processing

**Privacy:**
- Data minimization, anonymization, differential privacy (DP-SGD)
- Federated learning for on-device training
- PII detection in training data
- Model inversion / membership inference defenses

**Transparency:**
- Model cards (Google), datasheets for datasets
- Explainability: SHAP, LIME, Integrated Gradients
- Audit trails for decisions
- User-facing explanations (why this recommendation?)

**Governance:**
- AI ethics review board for high-risk models
- Incident response plan for harm
- Regular third-party audits
- Regulatory compliance (EU AI Act, etc.)

---

## Chapter 7: Additional Technical Questions

### Optimization & Training Dynamics

#### Q40: Optimizers: SGD vs Adam vs AdamW **[JUNIOR]**
**Compare optimizers. When to use each? What is weight decay coupling?**

**Answer & Explanation**

| Optimizer | Best For | Memory | Tuning |
|-----------|----------|--------|--------|
| SGD + Momentum | Convex, simple nets, large batch | Low | LR, momentum |
| Adam | Default for transformers, NLP | High (2× params) | LR, β₁, β₂, ε |
| AdamW | Transformers, weight decay | High | LR, weight decay |
| LAMB | Large batch BERT | High | LR, weight decay |
| Adafactor | Memory-constrained (TPUs) | Low | LR |

**Adam vs AdamW:** Adam couples weight decay with adaptive LR (ineffective). AdamW decouples: θ ← θ - η(∇L + λθ). **Use AdamW for transformers.**

**Learning Rate Schedules:**
- Cosine decay with warmup (standard for LLMs)
- Linear warmup + cosine decay
- Constant + cooldown (recent trend)
- Warmup steps: 0.5-2% of total steps

#### Q41: Gradient Accumulation **[SENIOR]**
**Explain gradient accumulation. How does it affect batch norm and effective batch size?**

**Answer & Explanation**

**Concept:** Accumulate gradients over k micro-batches before update:
∇L_eff = (1/k) ∑ᵢ ∇Lᵢ
Effective batch size = micro-batch × accumulation steps × GPUs.

**BatchNorm issue:** Statistics computed per micro-batch → noisy, biased.
**Solutions:**
- Use LayerNorm / GroupNorm instead (independent of batch size)
- SyncBatchNorm across GPUs (still per micro-batch)
- Virtual batch norm (reference batch)
- For LLMs: LayerNorm standard, no issue

**Memory:** Only gradients accumulate, activations freed each micro-batch. Enables large effective batch on limited VRAM.

#### Q42: Training Instability **[LEAD]**
**Causes and fixes: loss spikes, NaN, divergence. Debugging checklist.**

**Answer & Explanation**

**Common causes:**
- **High LR:** Reduce, add warmup
- **Gradient explosion:** Clip norm (1.0), use AdamW
- **Data issues:** NaN in input, label corruption, mixed precision overflow
- **Initialization:** Wrong scale for depth
- **Numerical precision:** FP16 without loss scaling
- **Architecture:** Dead neurons, attention collapse

**Debugging checklist:**
1. Log gradient norms per layer (wandb/tensorboard)
2. Check activation statistics (mean, std, min, max)
3. Verify loss components individually
4. Run with FP32 to isolate precision issues
5. Gradient checkpointing for memory
6. Anomaly detection: `torch.autograd.set_detect_anomaly(True)`

**Emergency fixes:**
- Reduce LR by 10×
- Increase gradient clipping
- Add label smoothing
- Check data pipeline for corrupted samples

### Computer Vision Specific

#### Q43: Object Detection: Two-stage vs One-stage **[SENIOR]**
**Compare Faster R-CNN vs YOLO/SSD/RetinaNet. When to use each?**

**Answer & Explanation**

**Two-stage (Faster R-CNN, Mask R-CNN):**
- RPN proposes regions → RoIAlign → classification + bbox regression
- Higher accuracy, slower (5-15 FPS)
- Better for small objects, high precision needs

**One-stage (YOLOv5/8/9, SSD, RetinaNet):**
- Dense prediction on grid/anchors, no RPN
- Faster (30-100+ FPS), slightly lower AP
- RetinaNet: Focal loss for class imbalance
- FCOS: Anchor-free, center-based

**Modern:** YOLOv8/v9 (real-time), DETR (transformer-based, end-to-end), RT-DETR (real-time DETR).

**Choose:** Two-stage for accuracy-critical (medical, autonomous), one-stage for real-time (mobile, edge, video).

#### Q44: Segmentation: Semantic vs Instance vs Panoptic **[SENIOR]**
**Explain the three segmentation tasks. Key architectures.**

**Answer & Explanation**

| Task | Output | Key Models |
|------|--------|------------|
| Semantic | Class per pixel | FCN, DeepLabV3+, SegFormer |
| Instance | Class + instance ID per pixel | Mask R-CNN, YOLACT, SOLOv2 |
| Panoptic | Unified: stuff + things | Panoptic FPN, Mask2Former |

**Key architectures:**
- **FCN:** Fully convolutional, upsampling via deconv
- **DeepLabV3+:** Atrous Spatial Pyramid Pooling (ASPP), encoder-decoder
- **SegFormer:** Transformer encoder + lightweight MLP decoder, no positional encoding
- **Mask2Former:** Masked attention, transformer decoder, universal for all three tasks

**Metrics:** mIoU (semantic), AP^mask (instance), PQ (panoptic).

### NLP Specific

#### Q45: Tokenization: BPE vs WordPiece vs SentencePiece **[JUNIOR]**
**Compare subword tokenization algorithms. Impact on multilingual models.**

**Answer & Explanation**

**BPE (Byte Pair Encoding):** Merge most frequent pairs iteratively. GPT-2/3/4, RoBERTa.
- Deterministic, fast
- Vocabulary fixed after training

**WordPiece:** Maximize likelihood of training data. BERT, DistilBERT.
- Probabilistic merges
- Handles unknown via `[UNK]`

**SentencePiece:** Unigram language model + BPE. T5, XLNet, Llama, Mistral.
- Treats input as raw text (no pre-tokenization)
- Better for languages without spaces (Chinese, Japanese)
- Subword regularization (sample multiple segmentations)

**Multilingual considerations:**
- Shared vocabulary across languages → cross-lingual transfer
- Vocabulary size trade-off: larger = better coverage, more params
- Llama 3: 128K vocab, optimized for code + multilingual
- Byte-level BPE (GPT-2): No `[UNK]`, handles any UTF-8

#### Q46: Language Model Evaluation **[SENIOR]**
**Benchmarks: MMLU, HumanEval, GSM8K, MT-Bench, Chatbot Arena. Limitations.**

**Answer & Explanation**

| Benchmark | What it Tests | Limitations |
|-----------|---------------|-------------|
| MMLU | Knowledge, reasoning (57 subjects) | Multiple choice, contamination |
| HumanEval | Code generation (164 problems) | Small, Python-only |
| GSM8K | Multi-step math reasoning | Grade school level |
| MT-Bench | Multi-turn conversation | LLM-as-judge bias |
| Chatbot Arena | Elo ratings (human preference) | Subjective, expensive |
| HELM | Holistic, scenarios | Complex to run |
| BIG-Bench | Beyond imitation game | Diverse, some outdated |

**Limitations of static benchmarks:**
- Data contamination (train on test)
- Goodhart's law: optimize for benchmark, not capability
- Static → memorization possible
- English-centric, Western-centric
- Don't measure: safety, long-context, tool use, factuality over time

**Better evaluation:** Custom evals on your data, human evaluation, red-teaming, production A/B tests.

---

## Appendix: Cheat Sheets

### Key Formulas

**Cross Entropy:** H(p,q) = -∑ p(x) log q(x)

**KL Divergence:** D_KL(P||Q) = ∑ P(x) log P(x)/Q(x)

**Adam Update:**
m_t = β₁ m_{t-1} + (1-β₁)g_t
v_t = β₂ v_{t-1} + (1-β₂)g_t²
m̂_t = m_t/(1-β₁ᵗ), v̂_t = v_t/(1-β₂ᵗ)
θ_t = θ_{t-1} - η m̂_t / (√v̂_t + ε)

**Attention:** Attn(Q,K,V) = softmax(QKᵀ/√d_k)V

**LoRA:** W_new = W + BA, B ∈ ℝᵈˣʳ, A ∈ ℝʳˣᵈ

**PSI:** ∑ (P_prod - P_train) ln(P_prod/P_train)

**F1:** 2 · P·R / (P + R)

### Common Acronyms

| Acronym | Meaning |
|---------|---------|
| SOTA | State of the Art |
| RAG | Retrieval-Augmented Generation |
| SFT | Supervised Fine-Tuning |
| RLHF | Reinforcement Learning from Human Feedback |
| DPO | Direct Preference Optimization |
| MoE | Mixture of Experts |
| LoRA | Low-Rank Adaptation |
| QLoRA | Quantized LoRA |
| FSDP | Fully Sharded Data Parallel |
| ZeRO | Zero Redundancy Optimizer |
| TP / PP / DP | Tensor / Pipeline / Data Parallelism |
| KV Cache | Key-Value Cache |
| ANN | Approximate Nearest Neighbor |
| PSI | Population Stability Index |
| MCC | Matthews Correlation Coefficient |
| ELBO | Evidence Lower Bound |

### Recommended Resources

**Papers:**
- Attention Is All You Need (Vaswani et al., 2017)
- BERT (Devlin et al., 2019)
- Scaling Laws (Kaplan et al., 2020; Hoffmann et al., 2022)
- LoRA (Hu et al., 2021), QLoRA (Dettmers et al., 2023)
- FlashAttention (Dao et al., 2022)
- Chinchilla (Hoffmann et al., 2022)
- Constitutional AI (Bai et al., 2022)
- DPO (Rafailov et al., 2023)

**Books:**
- Deep Learning (Goodfellow, Bengio, Courville)
- Pattern Recognition and ML (Bishop)
- Machine Learning Engineering (Andriy Burkov)
- Designing ML Systems (Chip Huyen)
- Building LLM Applications (Huyen, 2024)

**Courses:**
- CS231n (Stanford CNN), CS224n (Stanford NLP)
- Fast.ai Practical Deep Learning
- Full Stack Deep Learning (Bootcamp)
- ML Engineering for Production (Coursera/DeepLearning.AI)

---

## Index

**A** Activation functions, Adam/AdamW, Attention mechanisms, Autoencoders  
**B** Backpropagation, Batch normalization, Bayesian inference, Bias-variance, BPE tokenization  
**C** CLT, CNN architectures, Concept drift, Cross-validation, Curriculum learning  
**D** Data parallelism, Distillation, Distributed training, Dropout, Dynamic batching  
**E** Elastic Net, Embeddings, Evaluation metrics, Expert parallelism  
**F** Feature store, Fine-tuning (LoRA/QLoRA), FlashAttention, Focal loss  
**G** GANs, Gradient accumulation, Gradient clipping, Generative vs discriminative  
**H** Hyperparameter optimization, HPO methods  
**I** Inference optimization, Initialization  
**K** KL divergence, Knowledge distillation, KV cache  
**L** LayerNorm, LLMs, Loss functions  
**M** MLE/MAP, Model parallelism, MoE, MLOps, MCC  
**N** Normalization techniques  
**O** Optimizers, Overfitting/underfitting  
**P** Pipeline parallelism, Positional encoding, Pre-training objectives, Prompt engineering, PSI  
**Q** Quantization (PTQ/QAT/GPTQ/AWQ)  
**R** RAG, Regularization, Residual connections, RLHF/DPO, RoPE/ALiBi  
**S** Scaling laws, Segmentation, Speculative decoding, STAR method, System design  
**T** Tensor parallelism, Tokenization, Transfer learning, Transformer  
**V** Variational inference, Vision transformers  
**W** Weight decay, Weight initialization  
**Z** ZeRO optimizer

---

*Ready to ace your AI Engineer interview? This book contains 200+ carefully curated questions spanning every level from Junior to Staff/Principal. Each answer includes the "why" behind the "what" — the depth interviewers actually look for.*

**Topics Covered:** ML Fundamentals | Deep Learning | LLMs | RAG | MLOps | System Design | Behavioral | Leadership

**Connect:** @genai_guru | Yash-Kavaiya | yash.kavaiya3@gmail.com