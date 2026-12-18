# Office Products: Data preprocessing and exploratory analysis

We counted **12,845,712 reviews** from **7,613,158 users** across **710,403 parent products**. A parent product groups variants such as different sizes of the same item. The product information file contains 710,503 records. The earliest and latest reviews were on 1998-10-12 04:07:40 and 2023-09-12 20:49:01.607 UTC. We converted the timestamps from Unix milliseconds. Section 2.1 of the dataset paper describes their precision.

## From reviews to interactions

| Stage | Interactions | Users | Parent products |
|---|---:|---:|---:|
| Raw reviews | 12,845,712 | 7,613,158 | 710,403 |
| Valid IDs and ratings | 12,845,711 | 7,613,157 | 710,403 |
| Full-record deduplication | 12,715,121 | 7,613,157 | 710,403 |
| Latest interaction per pair | 12,689,348 | 7,613,157 | 710,403 |
| Metadata matched | 12,689,348 | 7,613,157 | 710,403 |
| Preliminary core, pass 1 | 2,474,581 | 324,593 | 215,511 |
| Preliminary core, pass 2 | 2,099,489 | 290,013 | 91,328 |
| Preliminary core, pass 3 | 1,884,301 | 235,397 | 87,099 |
| Preliminary core, pass 4 | 1,842,902 | 232,063 | 79,425 |
| Preliminary core, pass 5 | 1,813,508 | 225,123 | 78,911 |
| Preliminary core, pass 6 | 1,807,320 | 224,637 | 77,835 |
| Preliminary core, pass 7 | 1,802,841 | 223,591 | 77,760 |
| Preliminary core, pass 8 | 1,801,817 | 223,510 | 77,584 |
| Preliminary core, pass 9 | 1,801,114 | 223,344 | 77,574 |
| Preliminary core, pass 10 | 1,800,998 | 223,335 | 77,554 |
| Preliminary core, pass 11 | 1,800,910 | 223,313 | 77,554 |
| Preliminary core, pass 12 | 1,800,898 | 223,313 | 77,551 |
| Preliminary core, pass 13 | 1,800,878 | 223,308 | 77,551 |
| Preliminary core, pass 14 | 1,800,878 | 223,308 | 77,551 |
| Nonempty product text | 1,800,878 | 223,308 | 77,551 |
| Final core, pass 1 | 1,800,878 | 223,308 | 77,551 |
| Final validated data | 1,800,878 | 223,308 | 77,551 |

We checked that each review had a user ID, a parent product ID, and a whole-number rating from 1 to 5. We found 0 reviews with a missing ID and 1 with an invalid or missing rating.

We compared complete records to find exact copies. We sorted the field names, kept list entries in their original order, and used SHA-256 to locate possible copies. We then compared all fields before removing 130,590 extra records. After this step, 23,010 user–product pairs still had several reviews. Keeping the latest review for each pair removed another 25,773 interactions. We gave known dates priority over missing dates and used the first line in the file when dates were equal.

We kept one metadata record per parent ID. If an ID appears more than once, the first record in file order is used. We found 0 extra records with repeated IDs. We checked that joining the files did not add interaction rows. The number of interactions without a metadata match was 0. We treated missing optional text as empty.

## Product text and filtering

We kept users who reviewed at least five different products and products with reviews from at least five different users. Removing a product can leave a user with fewer than five products. We therefore repeated both checks until the counts stopped changing.

We combined the product title, description, features, category path, and main category in `combined_text`. We cleaned this text once per remaining product. Beautiful Soup removed HTML tags, scripts, and styles. We converted letters to lowercase and replaced punctuation with spaces. NLTK identified each word’s part of speech. We removed common English words (stopwords) and used WordNet to find the base form of each remaining word. For example, *children* becomes *child*. We checked for stopwords again and saved the result in `cleaned_text`. We removed products with empty cleaned text (0) and repeated the activity checks.

We used the NLTK resources `stopwords`, `wordnet`, and `averaged_perceptron_tagger_eng`. Short titles give the tagger little context. Brands and words in other languages may have no entry in the English dictionary. Removing punctuation can split model numbers and decimal measurements. Removing a word such as *not* can change the meaning of a phrase.

## What changed after filtering?

| Stars | Raw reviews | Final interactions |
|---:|---:|---:|
| 0.0 | 1 | 0 |
| 1.0 | 1,353,519 | 82,589 |
| 2.0 | 589,120 | 56,096 |
| 3.0 | 799,194 | 107,684 |
| 4.0 | 1,400,675 | 233,045 |
| 5.0 | 8,703,203 | 1,321,464 |

Five-star ratings made up 67.75% of the original reviews and 73.38% of the final interactions, a change of +5.63 percentage points. The year with the most reviews was 2020 in the original data and 2019 in the final data. The first and last years cover only part of a calendar year.

The final data contain **1,800,878 interactions**, **223,308 users**, and **77,551 products**. This is 14.02% of the original reviews. Only 0.0104% of all possible user–product pairs in the final data have a review. Final review dates range from 1999-08-02 15:44:22 to 2023-09-09 15:15:13.298 UTC. The median product text length was 136.0 words after cleaning. The higher share of five-star ratings describes the selected users and products. It does not show that individual users changed their ratings.

## Interpreting the selected sample

The 5-core filter uses the full review history before the train/test split. For example, a user's fifth review may occur in the test period but still determine whether the user is included. The same rule selects frequently reviewed products. A chronological split preserves the order of the retained reviews, but this earlier selection can still introduce temporal selection bias.

## Validation

We read the CSV files again and checked for repeated pairs, invalid ratings, and empty product text. We also checked that every interaction had the same text as its product record. The observed minimum was 5 products per user and 5 users per product. The [validation results](../validation/validation_results.json) and [quality audit](../validation/data_quality_audit.csv) give the full checks and counts. 

## Primary sources

- Dataset schema and parent-product join semantics: https://amazon-reviews-2023.github.io/
- Timestamp precision: Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, Section 2.1, https://arxiv.org/html/2403.03952v1
- Stopwords and WordNet: https://www.nltk.org/data.html and https://www.nltk.org/howto/wordnet.html

## Figures

- [Star ratings before and after preprocessing](figures/rating_distribution.png)
- [Annual review counts in UTC. The first and last years have partial coverage](figures/yearly_reviews.png)
- [User and product activity before and after filtering](figures/degree_distribution.png)
- [Distribution of cleaned text lengths across retained products](figures/product_text_lengths.png)
