# Stratified Field Speech Data Collection Design

To prevent ASR performance from collapsing outside clean urban recordings, field collection is stratified across five orthogonal dimensions before training or benchmarking:

| Stratification Axis | Target Buckets | Why It Matters for Reading Assessment |
| :--- | :--- | :--- |
| **Language & Dialect** | Hindi (Khari Boli, Bhojpuri-belt, Bundeli, Rajasthani-accented) + Marathi, Tamil, Bengali, Gujarati, Odia | Prevents dialectal pronunciation variants from being misclassified as reading substitutions |
| **Age & Gender** | Ages 6–7, 8–9, 10–12 (balanced M/F) | Captures pediatric formant shifts (shorter vocal tracts) across developmental stages |
| **Reading Level (ASER-style)** | Letter / Word / Paragraph / Story | Ensures sufficient real examples of hesitations, partial words, and self-corrections (not only fluent readers) |
| **Acoustic Environment** | Quiet indoor ($\ge 15\text{ dB}$ SNR), Classroom with fan/chatter ($5\text{–}15\text{ dB}$), Outdoor/corridor ($< 5\text{ dB}$) | Prevents model deletion spikes under real school noise floors |
| **Capture Hardware** | Budget Android (< ₹10,000), Mid-range Android, Tablet | Exposes mic frequency roll-off, DC offset, and clipping profiles early |

## Split Hygiene (Zero Leakage)
- **Speaker-disjoint splits:** A child appears in *only one* of `train`, `dev`, or `test`.
- **School/District holdout:** At least one district per language is held out entirely for `test` to measure true geographic and dialect generalization.
- **Passage balance:** Evaluate on both *seen* assessment passages and *unseen* passages to verify the model is not memorizing fixed texts.
