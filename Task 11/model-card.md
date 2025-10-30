# Model Card - Emotion Tagger for TV Transcripts

**Client**  
Content Intelligence Agency. They build tools for media makers to analyse their content. Our job was to deliver the core of a pipeline that takes a video, transcribes it, translates the text to English, and tags one of six core emotions plus neutral per sentence.

**File structure**  
- `transcripts_combined_core.csv` – merged in-domain training data  
- `goemotions_collapsed_majority.csv` – GoEmotions after collapsing and majority vote  
- [Error_Analysis.pdf](../Task%209/Error_Analysis.pdf) – detailed error analysis
- [Task 10_XAI.pdf](https://github.com/BredaUniversityADSAI/fae2-nlpr-group-group-24/blob/main/Task%2010/Task%2010_XAI.pdf)

---

## 1) Model overview

**Architecture**  
DeBERTa-v3-large (transformer encoder) fine-tuned for 7-way classification: happiness, sadness, anger, surprise, fear, disgust, neutral. Hidden size 1024, 24 transformer layers, multi-head self-attention. Classifier head: pooled token -> dropout -> linear to 7 logits.

**Purpose**  
Sentence-level emotion tagging in spoken-language transcripts from TV shows. Output is used for content analytics and editorial insights, not for clinical or individual profiling.

**Development context**  
- Trained locally on a single 5090 GPU.  
- Time and storage budget were tight, so we kept training short and focused.  
- Assumptions: input sentences are ASR transcripts, often short, sometimes noisy, then translated to English before classification. No features like intensity or fine-grained emotions.

**Key design choices (short)**  
- Two-stage curriculum: warm-start on GoEmotions, then domain fine-tune on transcripts.  
- Neutral downsampling + smoothed class weights to handle imbalance.  
- Instance weights to favor this year’s cleaner labels.  
- MC-Dropout at inference for a cheap ensemble effect.  
- Post-hoc neutral logit bias tuned on validation to correct class prior drift.

---

## 2) Intended use

**Primary uses**  
- Tag emotions per sentence in TV transcripts.  
- Aggregate tags to scene or episode level to study trends.  
- Drive dashboards that show share of emotions over time or by speaker.

**Out of scope**  
- No personal or clinical assessment.  
- No moderation or safety decisions without a human in the loop.  
- Not designed for fine emotion intensity, sarcasm detection, or multi-label emotion.

**Stakeholder fit**  
The tags integrate into the Content Intelligence Agency pipeline after transcription and translation. The target users are analysts and editors who want simple, stable signals they can aggregate.

---

## 3) Dataset details

### 3.1 In-domain transcripts
- **Source**: merged transcript data from two academic years.  
- **Labels**: last year had fine-grained emotions which we mapped to 6 core + neutral. This year’s data already used the 6 + neutral set.  
- Final counts (after merge):  

| Emotion   | Count |
|------------|--------|
| neutral    | 23268 |
| happiness  | 11823 |
| surprise   | 8520  |
| sadness    | 4494  |
| anger      | 4424  |
| fear       | 2524  |
| disgust    | 854   |

Total shape: `(55907, 4)` in `transcripts_combined_core.csv`.

**Holdout**  
Our group’s episode is a strict final test set. We never used it in training or validation.

**Mapping (last year -> core)**  

| Core Emotion | Mapped Categories |
|---------------|------------------|
| happiness | admiration, amusement, approval, caring, desire, excitement, gratitude, joy, love, optimism, pride, relief, pleasure, contentment |
| anger | anger, annoyance, disapproval, irritation, rage |
| sadness | sadness, disappointment, remorse, embarrassment, grief, shame, guilt |
| fear | fear, nervousness, anxiety |
| surprise | surprise, realization, confusion, curiosity |
| disgust | disgust, disgusted |
| neutral | neutral |


### 3.2 GoEmotions (external warm-start data)
- Source: GoEmotions (58,009 comments, 27 emotions + neutral, 3 annotators each).  
- We collapsed to core emotions using the mapping listed in the prompt.  
- Majority vote per comment id across the 3 annotations. In a tie, pick the first.  
- Final label counts after collapse and vote:  

| Emotion   | Count |
|------------|--------|
| happiness  | 25973 |
| neutral    | 16100 |
| anger      | 9135  |
| sadness    | 2829  |
| surprise   | 2559  |
| fear       | 792   |
| disgust    | 623   |

Total shape: `(58011, 3)` in `goemotions_collapsed_majority.csv`.

**Mapping**
| Core Emotion | Mapped Categories |
|---------------|------------------|
| happiness | admiration, amusement, approval, caring, curiosity, desire, excitement, gratitude, joy, love, optimism, pride, relief |
| sadness | disappointment, embarrassment, grief, remorse, sadness |
| anger | anger, annoyance, disapproval |
| fear | fear, nervousness |
| disgust | disgust |
| surprise | realization, surprise, confusion |
| neutral | neutral |


- We ended with 58,011 ids. Two extra ids appear in the raw annotator files but not in the filtered release. They are valid and do not move class balance in any meaningful way, so we kept them.

### 3.3 Splits and leakage control
- Validation groups come only from this year.  
- Training uses both years but explicitly excludes the validation groups.  
- The held-out test is our group’s episode. This helps reduce speaker and context leakage.

---

## 4) Training and inference

**Curriculum**
- **Stage A** – GoEmotions, 1 epoch, low learning rate.  
- **Stage B** – Transcripts, up to 3 epochs with early stopping on validation accuracy.

**Layer schedule**
- Freeze bottom 12 encoder layers for epoch 1, then unfreeze all.

**Sequences and batches**
- `MAX_LEN = 192`. Dynamic padding via `DataCollatorWithPadding`.  
- Group batches by length to reduce padding overhead.

**Imbalance controls**
- Train-only neutral downsampling with a cap of 3.5x the mean of the other classes.  
- Smoothed class weights in cross-entropy ($w_i \propto (1 / p_i)^{\alpha}$
, with `α = 0.4`), normalized to mean 1 and clipped to [0.5, 2.0].  
- Per-sample source weights: this-year 1.0, last-year 0.8; last-year “surprise” optionally ×0.7 or dropped if found too noisy.

**Optimization**
- Cross-entropy with vectorized per-example weighting.  
- AdamW, warmup ratio 0.06, weight decay 0.01.  
- LR: 1e-5 on Stage A, 7e-6 on Stage B.  
- fp32 for stability. Early stopping with patience 1 on both stages.

**Inference**
- MC-Dropout: 12 stochastic passes, average logits.  
- Validation-tuned neutral logit bias: add scalar `b` to the neutral logit at inference.  
- Optional prior shift correction is available but disabled by default.

---

## 5) Performance, evaluation and [error analysis](../Task%209/Error_Analysis.pdf)

**Final test set: “Kitchen Nightmares” (group-held-out)**  
Micro-F1 (overall) 0.7628  
Per-class precision / recall / F1 and support:

| Emotion        | Precision | Recall | F1-score | Support |
|----------------|----------------|-------------|-----------|------|
| happiness      | 0.7964 | 0.7739 | 0.7849 | 283 |
| neutral        | 0.7790 | 0.8561 | 0.8157 | 424 |
| anger          | 0.7432 | 0.7692 | 0.7560 | 143 |
| sadness        | 0.7273 | 0.7477 | 0.7373 | 107 |
| surprise       | 0.7353 | 0.6696 | 0.7009 | 112 |
| fear           | 0.6585 | 0.4655 | 0.5455 | 58 |
| disgust        | 0.6538 | 0.4146 | 0.5075 | 41 |
| accuracy       | —      | —      | 0.7628 | — |
| macro avg      | 0.7276 | 0.6710 | 0.6926 | 1168 |
| weighted avg   | 0.7595 | 0.7628 | 0.7585 | 1168 |

**What the errors look like (from [Error_Analysis.pdf](../Task%209/Error_Analysis.pdf))**  
- Valence bias: mild positives like “That’s good” are truly neutral but often tagged as happiness.
- Disgust vs anger: overlapping negative words trigger swaps, especially without prosody.
- Neutral vs surprise on short reactions (“Really?”, “Oh wow”): needs context to disambiguate.
- Sarcasm: literal positive words with negative intent often flip to happiness.
- Length effect: near-perfect accuracy for 1–5 token snippets, then a gradual drop as sentences get longer. 
- Calibration: minority classes are over-confident when wrong. Temperature scaling is a good next step.

**Why we think the setup helped**
- Group-held-out validation reduced leakage and matched test conditions.  
- Neutral downsampling and smoothed class weights lifted macro F1 without tanking precision on neutral.  
- Instance weights and the drop of noisy last-year “surprise” kept the model focused on cleaner labels.  
- MC-Dropout and the neutral bias made the predictions steadier and better calibrated for real transcripts.

---

## [Explainability and transparency (XAI)](https://github.com/BredaUniversityADSAI/fae2-nlpr-group-group-24/blob/main/Task%2010/Task%2010_XAI.pdf)

**What we ran and why**  
To see what the model pays attention to when it tags emotions, we applied three methods to our fine-tuned DeBERTa-v3-large: Gradient × Input, Conservative Propagation (LRP), and Input Perturbation. Together they show token importance from different angles and how stable a prediction is when we remove words.

**Gradient × Input**  
This highlights tokens that push the logits up or down for the predicted class by multiplying the output gradient with the input embeddings. On a neutral sentence like “Study hard, whatever for dinner service tomorrow night,” the model predicted happiness. Tokens such as “study,” “whatever,” and “tomorrow” had positive bars for happiness, while the rest went negative. This shows the model sometimes leans on surface words that often appear in upbeat contexts rather than on true emotional cues. It is a good quick check to catch when a correct-looking prediction is made for the wrong reasons.

**Conservative Propagation (LRP)**  
LRP redistributes the output score back through layers and attention heads and tends to give a cleaner picture with less noise from filler tokens. On the same sentence, LRP concentrated relevance on “hard” and “night,” which suggests a more balanced view of the sentence than Gradient × Input. In practice this made the explanations easier to read and closer to how a person would scan the line.

**Input Perturbation**  
Here we remove tokens starting from the most relevant and track the confidence curve. For the neutral example, confidence started below 0.5, dropped sharply toward ~0.29 after the first removals, then crept back up as more words were deleted. A steep early drop means the model relies on a few key tokens; the later recovery hints it will use backup cues if the top tokens are gone. The overall shape told us this specific prediction was fragile.

**Takeaways for this model**  
- The model can over-weight neutral or vaguely positive words and miss the real tone, especially in short lines. Gradient × Input made this visible.
- LRP gave steadier, more readable heatmaps and reduced the noise from punctuation and stop-words. We will prefer LRP plots in the report.
- Perturbation curves flagged brittle cases. When confidence collapses after one or two removals, we should be cautious with that prediction or ask for a bit more context.

**How we will use this**  
- Show LRP bars for a few sentences per class in the appendix so editors can see the model’s cues.
- Mark low-stability lines from the perturbation test for human review. 
- Add a few training examples that contrast surface-positive words used in neutral contexts, and keep a small context window during inference where possible.

**Known limits**  
- Explanations are local to a sentence and to one forward pass. They do not “prove” global behavior.  
- Heatmaps can look clean while the prediction is still wrong. We treat them as diagnostics, not as ground truth.

---

## 7) Recommendations for use

**Operational guidance**
- Aggregate at scene or segment level when possible. Sentence-level emotion is noisy by nature.  
- Keep MC-Dropout at 12 passes for high-stakes analyses. For fast exploratory work, 4–6 passes work reasonably well.  
- Retune the neutral logit bias on any new show before large-scale tagging. Use a few hundred labeled lines from that show to set `b`.  
- Watch out for sarcasm and short interjections. Complement with simple heuristics or a tiny context window if you can.  
- For reports, include per-label F1 and a confusion matrix so users see trade-offs.

**Failure modes**
- Sarcasm and irony.  
- Very long sentences with mixed emotions.  
- Under-represented labels (fear, disgust) may look confident but be wrong. Use calibration or thresholds.

**Fairness and representativeness**
- Transcripts are TV shows in our languages and domains. Real-world distribution may differ from the datasets we trained on. If you apply this to new genres or dialects, collect a small labeled sample and re-check metrics.

---

## 8) Sustainability considerations

**Training footprint (RTX 5090, 2 iterations)**
- Pre-train 2:44 min + fine-tune 5:19 min ⇒ 8.05 min per run.  
- We ran 2 iterations ⇒ 16.1 min = 0.268 h total.
- Simple estimate `kWh = average_power_kW × hours`:
  - GPU-only ~0.6 kW ⇒ 0.161 kWh
  - Whole system mid ~0.7 kW ⇒ 0.188 kWh
  - Busy system ~0.85 kW ⇒ 0.228 kWh
- If grid intensity is 0.35 kg CO₂e/kWh, the mid case ≈ 0.066 kg CO₂e (about 66 g).  
- Cost example at €0.30/kWh: mid case ≈ €0.056.

**Inference footprint (rule-of-thumb)**
Let `B` be batch size, `L` be average latency per batch (seconds), and `N` the number of sentences.  
Time `t ≈ N × (L / B)` and energy `kWh ≈ 0.7 kW × t/3600` (replace 0.7 with your measured system draw).

Example for `N=1,000`, `B=24`, `L=0.25 s` (conservative), single pass:
- Time ≈ `1000 × 0.25/24 = 10.4 s`  
- Energy ≈ `0.7 × 10.4/3600 = 0.0020 kWh`  
- With MC-Dropout 12 passes ≈ **0.024 kWh**.  
ASR and MT stages are usually the bigger energy users, so keeping the classifier lean helps but batching across the whole pipeline matters most.

**What we already do**
- Short fine-tuning with early stopping and a small warm-start stage.  
- Transfer learning instead of training from scratch.

---

## 9) Maintenance and versioning

- Fix random seeds in data loaders and trainers.  
- Log the exact data hashes for each run.  
- Save the tuned neutral bias with the model card.  
- Keep a small, stable validation pack from this year to detect drift.

---

## 10) Contact

- Team: Leon Kušić, Ceren Kurt, Szilárd Nagy, Filip Grosicki (group project for BUas).  
- Client: Content Intelligence Agency.

