# Original course scripts

These are the five step scripts from the AIE241 submission, kept unchanged for reference. They expect
`WELFake_Dataset.csv` in the working directory and write their outputs next to themselves.

They have been replaced by `src/misinfo/` and `scripts/`, which fix a few problems:

- no de-duplication before splitting, so some test articles also appeared in training;
- the 5,000-article sample in steps 2 and 4 was drawn from the full data, which gave very wide error bars;
- step 5's error analysis printed texts from a different sample than the one the predictions were made on;
- the trained weights and the exact test split were never saved, so the reported numbers can't be checked.
