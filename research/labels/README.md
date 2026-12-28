# Step 10 blind semantic labels

Sheets: `step10_labels_A.csv` (700 answers = 350 questions x 2 readers, annotator A) and
`step10_labels_B.csv` (100 answers = 50 of those questions, annotator B, for agreement).
Do not open `step10_key.csv` until labelling is done: it says which reader wrote each answer.

For each row, fill `correct` with 1 or 0:
- 1 = the answer states the same thing as `gold` (same entity, date, number or yes/no), even if it is wordy,
  phrased differently, or adds harmless extra words ("The album was released on October 22, 2012" -> 1).
- 0 = wrong, a different entity, refuses or says the information is missing, or names several candidates
  without committing to the gold one.
Use only the question and gold answer; do not look anything up. Label each row on its own.
A and B must be different people and must not see each other's labels.

When both are done, put the filled files back here under the same names and run
`python -m research.mapslab.run` (section A3).

# Stage 0a blind audit (2026-12-28 panel)

`stage0a_audit_sheet.csv`: 200 answers to 100 questions from 3000-4999 (50 where the SFT and GRPO readers disagree
at t1, 50 where the SFT reader changes its answer between t1 and t3), shuffled, without saying who wrote them.
Fill `correct` with the same 1/0 rules as above. The `question` column is filled by
`python scripts/fill_audit_questions.py` (needs Hugging Face access). Do not open `stage0a_audit_key.csv` before
labelling is done. Panel rule: if fewer than 70% of the disagreements and flips are real factual errors, expand the
audit before claiming any mechanism.
