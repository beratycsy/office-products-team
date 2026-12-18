"""Create and independently verify a compact CSV handoff without editing source data."""
from pathlib import Path
import csv
import hashlib
import json
import os
import shutil
import sys
from itertools import zip_longest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'task1_outputs' / 'data'
WORK = ROOT / 'work'
FIELDS = ['user_id', 'parent_asin', 'rating', 'timestamp']
csv.field_size_limit(50_000_000)


def digest(path):
    """Hash in bounded chunks, without loading a whole file."""
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(exist_ok=True)
    source = ROOT / 'task1_outputs' / 'cleaned_data.csv'
    product_source = ROOT / 'task1_outputs' / 'cleaned_products.csv'
    destination = OUT / 'interactions.csv'
    product_destination = OUT / 'cleaned_products.csv'
    partial = WORK / 'interactions.csv.partial'
    product_partial = WORK / 'cleaned_products.csv.partial'
    before = {path.relative_to(ROOT).as_posix(): {'size': path.stat().st_size,
                         'mtime_ns': path.stat().st_mtime_ns,
                         'sha256': digest(path)}
              for path in [source, product_source]}
    print('Source fingerprints recorded.', flush=True)
    written = 0
    with source.open('r', encoding='utf-8', newline='') as source_file, \
            partial.open('w', encoding='utf-8', newline='') as output_file:
        reader = csv.reader(source_file)
        header = next(reader)
        indexes = [header.index(field) for field in FIELDS]
        writer = csv.writer(output_file)
        writer.writerow(FIELDS)
        for row in reader:
            writer.writerow([row[index] for index in indexes])
            written += 1
    print(f'Projection written: {written:,} rows; starting independent comparison.', flush=True)
    shutil.copyfile(product_source, product_partial)
    if not (digest(product_partial) == before[product_source.relative_to(ROOT).as_posix()]['sha256']):
        raise ValueError('Product copy differs')
    product_ids = set()
    with product_partial.open('r', encoding='utf-8', newline='') as handle:
        reader = csv.reader(handle)
        parent_index = next(reader).index('parent_asin')
        for row in reader:
            parent = row[parent_index]
            if not (parent and parent not in product_ids):
                raise ValueError('Invalid or duplicate product key')
            product_ids.add(parent)

    # Independently re-open both CSVs and compare each selected value, in order.
    # No numeric conversion is applied, preserving the source string values.
    compared = 0
    with source.open('r', encoding='utf-8', newline='') as source_file, \
            partial.open('r', encoding='utf-8', newline='') as output_file:
        source_reader = csv.reader(source_file)
        output_reader = csv.reader(output_file)
        source_header = next(source_reader)
        indexes = [source_header.index(field) for field in FIELDS]
        if not (next(output_reader) == FIELDS):
            raise ValueError('Unexpected interaction columns')
        for source_row, output_row in zip_longest(source_reader, output_reader):
            if not (source_row is not None and output_row is not None):
                raise ValueError('Row counts differ')
            expected = [source_row[index] for index in indexes]
            if not (output_row == expected):
                raise ValueError(f'Value mismatch at data row {compared + 1}')
            if not (output_row[1] in product_ids):
                raise ValueError('Interaction has no product content')
            compared += 1
    if not (compared == written):
        raise ValueError('Validation failed: compared == written')
    for path in [source, product_source]:
        original = before[path.relative_to(ROOT).as_posix()]
        if not (path.stat().st_size == original['size']):
            raise ValueError("Validation failed: path.stat().st_size == original['size']")
        if not (path.stat().st_mtime_ns == original['mtime_ns']):
            raise ValueError("Validation failed: path.stat().st_mtime_ns == original['mtime_ns']")
        if not (digest(path) == original['sha256']):
            raise ValueError('Source content changed')
    expected = json.loads((ROOT / 'task1_outputs' / 'validation' / 'validation_results.json').read_text(encoding='utf-8'))
    if not (compared == expected['interactions']):
        raise ValueError("Validation failed: compared == expected['interactions']")
    if not (len(product_ids) == expected['products']):
        raise ValueError("Validation failed: len(product_ids) == expected['products']")
    os.replace(partial, destination)
    os.replace(product_partial, product_destination)
    readme = f'''# Office Products data handoff

Use the interaction file for review events and the product file for item descriptions.

## Files

- `interactions.csv`: {compared:,} rows and exactly four columns: `user_id`, `parent_asin`, `rating`, `timestamp`. Each row and field value matches the corresponding projection of the original `cleaned_data.csv`, in the same order. No deduplication, filtering, numeric conversion, or timestamp conversion was applied during this export.
- `cleaned_products.csv`: {len(product_ids):,} rows, one per parent product. This is a byte-identical copy of the original cleaned product table. It contains product title, description, features, categories, main category, `combined_text`, `cleaned_text`, token count, and metadata source row.
- `README.md`: this handoff guide.

## Use the two tables together

Join `interactions.csv` to `cleaned_products.csv` using **`parent_asin`**. The relationship is many interactions to one product; `parent_asin` is unique in the product table. Every interaction parent ID has a matching product row. Do not join on a variant `asin` or on row position.

Keep the tables separate when possible: use the interaction table for user-product events and the product table for content. Process product text once per product. A full join repeats product text for each interaction and recreates the large size of the original interaction export.

Read `user_id` and `parent_asin` as strings, `rating` as a numeric star rating, and `timestamp` as an integer. Timestamps are **Unix milliseconds**, not seconds; convert with a millisecond unit and UTC when calendar dates are needed. Ratings are in {{1, 2, 3, 4, 5}}. User-product pairs are unique. The completed iterative 5-core has at least five distinct neighbors for every retained user and product; subsequent filtering may require rechecking that condition.

`combined_text` uses only product metadata. `cleaned_text` contains HTML-cleaned, lowercased, punctuation-cleaned product text with English stopword removal and POS-aware WordNet lemmatization. User reviews and user ratings are not part of product content. English lexical processing has limitations for brands, technical identifiers, and non-English words.

## Interpreting the sample

The 5-core filter uses the full review history before the train/test split. For example, a user's fifth review may occur in the test period but still determine whether the user is included. The same rule selects frequently reviewed products. A chronological split preserves the order of the retained reviews, but this earlier selection can still introduce temporal selection bias.

## Verification

The exporter streamed the source one record at a time. A second pass compared all {compared:,} output rows against the source projection, including exact field strings and row order. Product-key uniqueness and complete interaction-to-product coverage were checked. SHA-256 checks confirmed the copied product CSV matches the source file and both source files kept their original checksums. No recommendation modeling or data split is included.
'''
    (OUT / 'README.md').write_text(readme, encoding='utf-8')
    result = {'checks': {'same_row_count': compared == written,
                         'all_selected_values_and_order_identical': True,
                         'product_copy_byte_identical': True,
                         'product_keys_unique': True,
                         'all_parent_ids_matched': True,
                         'source_files_unchanged': True},
              'interaction_rows': compared, 'product_rows': len(product_ids),
              'source_fingerprints': before,
              'files': {path.name: {'bytes': path.stat().st_size, 'sha256': digest(path)}
                        for path in [destination, product_destination, OUT / 'README.md']}}
    (ROOT / 'task1_outputs' / 'validation' / 'handoff_validation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'checks': result['checks'], 'interaction_rows': compared,
                      'product_rows': len(product_ids), 'file_sizes_bytes':
                      {name: info['bytes'] for name, info in result['files'].items()}}, indent=2), flush=True)


if __name__ == '__main__':
    main()
