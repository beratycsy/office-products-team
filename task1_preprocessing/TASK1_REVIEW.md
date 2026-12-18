# Task 1 review

**Outcome.** Both delivered CSVs match the submission byte for byte. Task 2 can use the same data. This review covers only Task 1.

| Check | Evidence |
|---|---|
| Full delivered files | 1,800,878 rows and unique user–product pairs, 223,308 users, and 77,551 unique product rows. Every rating is a whole number from 1 to 5. All IDs, timestamps and cleaned texts are present. Every interaction matches one product. The minimum is five different neighbours on each side. |
| Dates and source content | The final Unix millisecond values give UTC dates from 1999-08-02 to 2023-09-09. All five product content fields and parent IDs match their recorded source metadata lines. |
| Full-data cross-check | The raw files contain 12,845,712 reviews and 710,503 metadata records. An independent query selected the latest valid event per pair and repeated the 5-core filter. It reproduced every final pair, rating and timestamp. The active run’s saved record hashes also support the removal of 130,590 exact copies. A further 25,773 reviews were removed when selecting the latest event per pair. |
| Reports and figures | All 22 count rows agree with the EDA and LaTeX tables. Independent counts reproduce the rating, year, activity and text-length distributions. All four plots rendered from the checked data match the delivered PNGs pixel for pixel. |
| Source inspection | Exact duplicates use all JSON fields. Equal timestamps use the earliest source line. Metadata uses the first record per parent ID. Product text uses metadata only. The code applies HTML cleaning, lowercase, punctuation removal, English stopwords and WordNet lemmatization with part-of-speech tags. |
| Small execution test | A fresh Python 3.12 environment installed the pinned packages and downloaded all three NLTK resources. The documented Windows launcher processed a compressed fixture with malformed lines, missing IDs and dates, an invalid rating, duplicates, a missing metadata match and an empty product text. After empty text was removed, a user fell below the threshold. Filtering again left the expected 25 pairs across five users and five products. The text test produced *child notebook*. |

**Corrections.** The resume check used to reject an identical input file if its modification time had changed. It now checks size and SHA-256. A second fixture run resumed after a time change and rejected a same-size file with different content. The LaTeX check now compares every saved row with the CSV, including the stage label and row order. The READMEs and report explain how filtering affects the population.

**Limits.** The full production NLP run was not repeated. The reviewed CSVs retain their original checksums. Filtering uses the full history before the train/test split, so later reviews can affect which users and products qualify. Evaluation therefore describes this selected population and can still have temporal selection bias.

See [full-data measurements and checksums](validation/review_checks.json).
