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
