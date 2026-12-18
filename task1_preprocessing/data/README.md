# Office Products data handoff

Use the interaction file for review events and the product file for item descriptions.

> **Submission ZIP:** the two CSV files (about 385 MB) are not included in the submission ZIP, which contains the report and the code only. Place them in this folder to repeat the evaluations or to use the GUI's profile explanation. The GUI's recommendations work without them.

## Files

- `interactions.csv`: 1,800,878 rows and exactly four columns: `user_id`, `parent_asin`, `rating`, `timestamp`. Each row and field value matches the corresponding projection of the original `cleaned_data.csv`, in the same order. No deduplication, filtering, numeric conversion, or timestamp conversion was applied during this export.
- `cleaned_products.csv`: 77,551 rows, one per parent product. This is a byte-identical copy of the original cleaned product table. It contains product title, description, features, categories, main category, `combined_text`, `cleaned_text`, token count, and metadata source row.
- `README.md`: this handoff guide.

## Use the two tables together

Join `interactions.csv` to `cleaned_products.csv` using **`parent_asin`**. The relationship is many interactions to one product; `parent_asin` is unique in the product table. Every interaction parent ID has a matching product row. Do not join on a variant `asin` or on row position.

Keep the tables separate when possible: use the interaction table for user-product events and the product table for content. Process product text once per product. A full join repeats product text for each interaction and recreates the large size of the original interaction export.

Read `user_id` and `parent_asin` as strings, `rating` as a numeric star rating, and `timestamp` as an integer. Timestamps are **Unix milliseconds**, not seconds; convert with a millisecond unit and UTC when calendar dates are needed. Ratings are in {1, 2, 3, 4, 5}. User-product pairs are unique. The completed iterative 5-core has at least five distinct neighbors for every retained user and product; subsequent filtering may require rechecking that condition.

`combined_text` uses only product metadata. `cleaned_text` contains HTML-cleaned, lowercased, punctuation-cleaned product text with English stopword removal and POS-aware WordNet lemmatization. User reviews and user ratings are not part of product content. English lexical processing has limitations for brands, technical identifiers, and non-English words.

## Interpreting the sample

The 5-core filter uses the full review history before the train/test split. For example, a user's fifth review may occur in the test period but still determine whether the user is included. The same rule selects frequently reviewed products. A chronological split preserves the order of the retained reviews, but this earlier selection can still introduce temporal selection bias.

## Verification

The exporter streamed the source one record at a time. A second pass compared all 1,800,878 output rows against the source projection, including exact field strings and row order. Product-key uniqueness and complete interaction-to-product coverage were checked. SHA-256 checks confirmed the copied product CSV matches the source file and both source files kept their original checksums. No recommendation modeling or data split is included.
