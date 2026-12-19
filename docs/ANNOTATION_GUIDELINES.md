# Hindi & Indic Oral Reading Assessment — Annotation Guidelines

## 1. Core Principle: Transcribe What Was Spoken, Not What Was Printed
Annotators must transcribe **verbatim acoustic reality**. Never silently correct a child's mispronunciation into the expected passage word—auto-correcting transcripts hides the exact errors our ASR and miscue detector must learn.

## 2. Tag Schema

| Tag | Syntax | When to Use | Training / Scoring Handling |
| :--- | :--- | :--- | :--- |
| **Hesitation** | `[HESITATION]` | Silent pause $\ge 1.5\text{ s}$ before attempting a word | Logged as fluency event; stripped from CTC text |
| **Partial Word** | `[PARTIAL]` | Truncated or sounded-out fragment without full word (e.g., `[PARTIAL] किता`) | Kept verbatim in acoustic training; scored as partial miscue |
| **Self-Correction** | `[SELF_CORR]` | Immediate recovery after a false start (e.g., `[PARTIAL] किता [SELF_CORR] किताब`) | Counts toward WCPM; logged as self-correction event |
| **Repetition** | `[REPETITION]` | Repeated word or phrase already read | Logged as fluency event; does not double-count WCPM |
| **Background Speech** | `[BG_SPEECH]...[/BG_SPEECH]` | Audible chatter from peers or nearby class | Excluded from child ASR targets; flagged in QC |
| **Teacher Prompt** | `[TEACHER_PROMPT]...[/TEACHER_PROMPT]` | Assessor supplies the word for the child | Excluded from child WCPM; target word marked as prompted/omission |
| **Unintelligible** | `[UNINTELLIGIBLE]` | Audio masked by severe noise/clipping | Excluded from CTC alignment loss |

## 3. Dialectal Variation vs. Reading Error Policy
- **Acceptable regional accent (mark `CORRECT`):** Consistent phonetic shifts tied to regional Hindi/Indic varieties (e.g., `/ʃ/` realized as `/s/` in parts of Eastern UP/Bihar, or aspirated/unaspirated lenition) that do not alter lexical identity.
- **True reading error (mark `SUBSTITUTION`):** Lexical replacement (`घर` read as `फल`), dropped syllables (`किताब` read as `किता`), or vowel/matra inversions changing word meaning (`दिन` vs. `दीन`).

## 4. Quality Gates & Inter-Annotator Agreement (IAA)
- **Double-annotation audit:** Minimum 10% of every field batch is double-annotated blindly.
- **Release thresholds:**
  - Word-level miscue **Cohen's Kappa ($\kappa$) $\ge 0.80$**
  - Passage-level WCPM **ICC(2,1) $\ge 0.90$**
- Batches failing either threshold trigger an adjudication review and guideline refinement before entering training or benchmark splits.
