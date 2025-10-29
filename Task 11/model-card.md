# Model Card - Emotion Tagger for TV Transcripts

**Client**  
Content Intelligence Agency. They build tools for media makers to analyse their content. Our job was to deliver the core of a pipeline that takes a video, transcribes it, translates the text to English, and tags one of six core emotions plus neutral per sentence.

**File structure**  
- `transcripts_combined_core.csv` – merged in-domain training data  
- `goemotions_collapsed_majority.csv` – GoEmotions after collapsing and majority vote  
- [Error_Analysis.pdf](../Task%209/Error_Analysis.pdf) – detailed error analysis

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

## 6) Explainability and transparency (XAI)

(https://github.com/BredaUniversityADSAI/fae2-nlpr-group-group-24/blob/main/Task%2010/Task%2010_XAI.pdf)_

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

- DeBERTa-v3-large is compute heavy. We kept total epochs low and used a short warm-start on GoEmotions to cut training time.  
- Downsampling neutral reduces the number of updates and speeds training.  
- If you deploy at scale, consider:  
  - mixed precision and gradient checkpointing during re-training,  
  - quantized inference (int8) for CPU users,  
  - turning MC-Dropout off for bulk pre-tagging and on for audit samples,  
  - caching sentence embeddings if you batch the same shows repeatedly.  
- Re-train only when distribution shifts. Most fixes can be done with bias tuning and calibration rather than a full new run.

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

