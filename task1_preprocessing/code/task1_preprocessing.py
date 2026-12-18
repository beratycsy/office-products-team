"""Task 1 only: bounded-memory ingestion, quality audit, iterative core, and EDA.

Run with Python 3.12+. All database mutations have transactional checkpoints.
Original input files are opened read-only. No recommendation model is built.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if (ROOT / '.task1_packages').exists():
    sys.path.insert(0, str(ROOT / '.task1_packages'))
import csv, gzip, hashlib, html, json, math, os, re, shutil
from datetime import datetime, timezone
from functools import lru_cache
import duckdb, psutil

OUT = ROOT / 'task1_outputs'
REPORT = OUT / 'report'
VALIDATION = OUT / 'validation'
WORK = ROOT / 'work'
for directory in (REPORT / 'figures', VALIDATION, WORK / 'spill'):
    directory.mkdir(parents=True, exist_ok=True)
DB = duckdb.connect(str(WORK / 'checkpoint.duckdb'))
DB.execute("SET memory_limit='2GB'")
DB.execute('SET threads=4')
DB.execute("SET preserve_insertion_order=false")
DB.execute("SET temp_directory='" + (WORK / 'spill').as_posix().replace("'", "''") + "'")
DB.execute('CREATE TABLE IF NOT EXISTS state (key VARCHAR PRIMARY KEY, value VARCHAR)')

def log(message):
    """Persist concise English progress without exposing raw records."""
    line = datetime.now(timezone.utc).isoformat() + ' ' + message
    print(line, flush=True)
    with (WORK / 'processing.log').open('a', encoding='utf-8') as handle:
        handle.write(line + '\n')

def get(key, default=None):
    row = DB.execute('SELECT value FROM state WHERE key=?', [key]).fetchone()
    return json.loads(row[0]) if row else default

def put(key, value):
    DB.execute('INSERT OR REPLACE INTO state VALUES (?,?)', [key, json.dumps(value)])

def scalar(sql):
    return DB.execute(sql).fetchone()[0]

def export(sql, name):
    """Replace a derived CSV atomically after a successful export."""
    if name in ('cleaned_data.csv', 'cleaned_products.csv'):
        target = OUT / name
    elif name in ('preprocessing_counts.csv', 'data_quality_audit.csv'):
        target = VALIDATION / name
    else:
        target = REPORT / name
    partial = WORK / (target.name + '.partial')
    partial.unlink(missing_ok=True)
    sql_path = partial.as_posix().replace("'", "''")
    DB.execute(f"COPY ({sql}) TO '{sql_path}' (HEADER, DELIMITER ',')")
    os.replace(partial, target)

def write_json(name, obj):
    target = (REPORT if name == 'eda_summary.json' else VALIDATION) / name
    temp = WORK / (target.name + '.partial')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temp, target)

def open_input(path):
    with path.open('rb') as handle:
        magic = handle.read(2)
    return gzip.open(path, 'rb') if magic == b'\x1f\x8b' else path.open('rb')

def flatten(value):
    """Keep only genuine strings in optional content fields; never invent text."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return ' '.join(filter(None, (flatten(item) for item in value)))
    return ''

def identifier(value):
    return value if isinstance(value, str) and value.strip() else ''

def preflight():
    previous = get('manifest')
    info = {'python': sys.version, 'logical_cpus': os.cpu_count(),
            'memory_total_bytes': psutil.virtual_memory().total,
            'memory_available_bytes': psutil.virtual_memory().available,
            'disk_free_bytes': shutil.disk_usage(ROOT).free,
            'duckdb_memory_limit': '2GB', 'duckdb_threads': 4, 'inputs': []}
    for name in ['Office_Products.jsonl', 'meta_Office_Products.jsonl']:
        path = ROOT / name
        stat = path.stat()
        old = next((x for x in previous['inputs'] if x['name'] == name), None) if previous else None
        if old and old['size_bytes'] != stat.st_size:
            raise RuntimeError('Input size changed. Start a separate project with a fresh work directory.')
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            magic = handle.read(4)
            handle.seek(0)
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        with open_input(path) as handle:
            fields = {}
            for line in handle:
                try:
                    sample = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if isinstance(sample, dict):
                    fields = {key: type(value).__name__ for key, value in sample.items()}
                    break
        item = {'name': name, 'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                'sha256': digest.hexdigest(), 'magic_hex': magic.hex(),
                'actual_format': 'gzip JSONL' if magic[:2] == b'\x1f\x8b' else 'uncompressed JSONL',
                'first_valid_object_field_types': fields}
        if old and old['sha256'] != item['sha256']:
            raise RuntimeError('Input checksum changed. Start a separate project with a fresh work directory.')
        info['inputs'].append(item)
    put('manifest', info)
    write_json('input_manifest.json', info)
    log('Preflight complete; source hashes recorded.')

REVIEW_SCHEMA = {'source_row':'BIGINT','user_id':'VARCHAR','parent_asin':'VARCHAR',
                 'rating':'DOUBLE','timestamp':'BIGINT','asin':'VARCHAR',
                 'verified_purchase':'VARCHAR','helpful_vote':'BIGINT','record_hash':'VARCHAR'}
META_SCHEMA = {'source_row':'BIGINT','parent_asin':'VARCHAR','product_title':'VARCHAR',
               'description':'VARCHAR','features':'VARCHAR','categories':'VARCHAR',
               'main_category':'VARCHAR','combined_text':'VARCHAR','record_hash':'VARCHAR'}

def ingest(kind):
    """Stream 50,000-line chunks; commit data, byte offset, and audit together."""
    schema = REVIEW_SCHEMA if kind == 'reviews' else META_SCHEMA
    path = ROOT / ('Office_Products.jsonl' if kind == 'reviews' else 'meta_Office_Products.jsonl')
    DB.execute(f"CREATE TABLE IF NOT EXISTS {kind} (" + ','.join(k+' '+v for k,v in schema.items()) + ')')
    progress = get('ingest_' + kind, {'offset':0,'lines':0,'malformed':0,'fields':{},'done':False})
    if progress['done']:
        return
    chunk_path = WORK / ('ingest_' + kind + '.csv')
    with open_input(path) as handle:
        handle.seek(progress['offset'])
        while True:
            consumed = 0
            with chunk_path.open('w', newline='', encoding='utf-8') as chunk:
                writer = csv.writer(chunk)
                writer.writerow(schema)
                for _ in range(50000):
                    line = handle.readline()
                    if not line:
                        break
                    consumed += 1
                    progress['lines'] += 1
                    try:
                        record = json.loads(line)
                        if not isinstance(record, dict):
                            raise ValueError('Non-object JSON')
                    except (ValueError, UnicodeError):
                        progress['malformed'] += 1
                        continue
                    # For every observed field, count presence, nulls, and empty values separately.
                    for field, value in record.items():
                        stats = progress['fields'].setdefault(field, [0,0,0])
                        stats[0] += 1
                        stats[1] += value is None
                        stats[2] += isinstance(value, (str,list,dict)) and not value
                    canonical = json.dumps(record, sort_keys=True, separators=(',',':'), ensure_ascii=False)
                    digest = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
                    parent = identifier(record.get('parent_asin'))
                    if kind == 'reviews':
                        rating = record.get('rating')
                        rating = rating if isinstance(rating,(int,float)) and not isinstance(rating,bool) and math.isfinite(rating) else None
                        stamp = record.get('timestamp')
                        stamp = stamp if isinstance(stamp,int) and not isinstance(stamp,bool) and -(2**63) <= stamp < 2**63 else None
                        vote = record.get('helpful_vote')
                        vote = vote if isinstance(vote,int) and not isinstance(vote,bool) else None
                        row = [progress['lines'],identifier(record.get('user_id')),parent,rating,stamp,
                               identifier(record.get('asin')),record.get('verified_purchase'),vote,digest]
                    else:
                        values = [flatten(record.get(k)) for k in ['title','description','features','categories','main_category']]
                        row = [progress['lines'], parent, *values, ' '.join(filter(None, values)), digest]
                    writer.writerow(row)
            progress['offset'] = handle.tell()
            progress['done'] = consumed == 0
            DB.execute('BEGIN')
            try:
                if consumed:
                    DB.execute(f"INSERT INTO {kind} SELECT * FROM read_csv(?, header=true, columns=?, nullstr='', max_line_size=50000000, buffer_size=67108864)", [str(chunk_path),schema])
                put('ingest_' + kind, progress)
                DB.execute('COMMIT')
            except Exception:
                DB.execute('ROLLBACK')
                raise
            if progress['lines'] % 1000000 == 0 or progress['done']:
                log(f"{kind}: {progress['lines']:,} lines committed; complete={progress['done']}")
            if progress['done']:
                chunk_path.unlink(missing_ok=True)
                break

def verify_duplicate_hashes(kind):
    """Verify full canonical-record equality for every repeated SHA-256 group.

    Hashes only locate candidates; exact equality decides duplicates. A collision
    stops processing rather than incorrectly deleting a distinct record.
    """
    if get('hash_verified_' + kind):
        return
    hashes = {row[0] for row in DB.execute(f'SELECT record_hash FROM {kind} GROUP BY 1 HAVING count(*)>1').fetchall()}
    if hashes:
        path = ROOT / ('Office_Products.jsonl' if kind == 'reviews' else 'meta_Office_Products.jsonl')
        import sqlite3
        check = sqlite3.connect(str(WORK / ('exact_check_' + kind + '.sqlite')))
        check.execute('CREATE TABLE IF NOT EXISTS candidates (hash TEXT PRIMARY KEY, canonical TEXT)')
        check.execute('DELETE FROM candidates')
        with open_input(path) as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                    if not isinstance(record,dict):
                        continue
                except (ValueError,UnicodeError):
                    continue
                canonical = json.dumps(record,sort_keys=True,separators=(',',':'),ensure_ascii=False)
                digest = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
                if digest in hashes:
                    old = check.execute('SELECT canonical FROM candidates WHERE hash=?',(digest,)).fetchone()
                    if old and old[0] != canonical:
                        raise RuntimeError('SHA-256 collision: exact duplicate resolution required.')
                    check.execute('INSERT OR IGNORE INTO candidates VALUES (?,?)',(digest,canonical))
        check.commit()
        check.close()
    put('hash_verified_' + kind, True)
    log(f'{kind}: exact duplicate candidate verification complete ({len(hashes):,} repeated groups).')

def stage(name, table):
    DB.execute('CREATE TABLE IF NOT EXISTS counts (stage VARCHAR PRIMARY KEY, interactions BIGINT, users BIGINT, products BIGINT)')
    values = DB.execute(f'SELECT count(*),count(DISTINCT user_id),count(DISTINCT parent_asin) FROM {table}').fetchone()
    DB.execute('INSERT OR REPLACE INTO counts VALUES (?,?,?,?)',[name,*values])
    log(f'{name}: interactions={values[0]:,}, users={values[1]:,}, products={values[2]:,}')
    return values

def audit(metric, count, action, population='reviews'):
    DB.execute('CREATE TABLE IF NOT EXISTS audit (population VARCHAR, metric VARCHAR, count BIGINT, action VARCHAR, PRIMARY KEY(population,metric))')
    DB.execute('INSERT OR REPLACE INTO audit VALUES (?,?,?,?)',[population,metric,int(count),action])

def build_clean():
    if get('clean_built'):
        return
    stage('01_raw_reviews','reviews')
    for kind in ['reviews','metadata']:
        progress = get('ingest_' + kind)
        total = scalar(f'SELECT count(*) FROM {kind}')
        audit('source_lines',progress['lines'],'Read-only streaming ingestion',kind)
        audit('parsed_records',total,'Successfully parsed JSON objects',kind)
        audit('malformed_lines',progress['malformed'],'Excluded; no fabricated values',kind)
        for field, (present,nulls,empty) in progress['fields'].items():
            for suffix, count in [('absent',total-present),('null',nulls),('empty',empty)]:
                audit(field+'_'+suffix,count,'Observed on raw parsed records; categories may overlap across fields',kind)
        audit('exact_duplicate_excess',scalar(f'SELECT count(*)-count(DISTINCT record_hash) FROM {kind}'),
              'Canonical full-record equality verified; retain earliest source line',kind)
    valid = "user_id IS NOT NULL AND parent_asin IS NOT NULL AND rating IN (1,2,3,4,5)"
    audit('missing_required_ids',scalar('SELECT count(*) FROM reviews WHERE user_id IS NULL OR parent_asin IS NULL'),'Exclude')
    audit('invalid_rating',scalar('SELECT count(*) FROM reviews WHERE rating IS NULL OR rating NOT IN (1,2,3,4,5)'),'Exclude; valid ratings are integer stars 1 to 5')
    audit('invalid_or_missing_timestamp',scalar('SELECT count(*) FROM reviews WHERE timestamp IS NULL OR timestamp<0 OR timestamp>1696118400000'),
          'Do not invent dates; null dates sort last; out-of-range values retained and audited')
    DB.execute(f'CREATE OR REPLACE TABLE valid AS SELECT * FROM reviews WHERE {valid}')
    stage('02_valid_ids_and_ratings','valid')
    DB.execute('CREATE OR REPLACE TABLE deduplicated AS SELECT * FROM valid QUALIFY row_number() OVER (PARTITION BY record_hash ORDER BY source_row)=1')
    stage('03_exact_duplicates_removed','deduplicated')
    audit('exact_duplicates_removed_after_validity',scalar('SELECT (SELECT count(*) FROM valid)-(SELECT count(*) FROM deduplicated)'), 'Remove full-record duplicates')
    pairs = scalar('SELECT count(*) FROM (SELECT user_id,parent_asin FROM deduplicated GROUP BY 1,2 HAVING count(*)>1)')
    audit('repeated_user_product_groups',pairs,'Retain latest timestamp; ties retain earliest source line')
    audit('raw_repeated_user_product_excess',scalar('SELECT sum(n-1) FROM (SELECT count(*) n FROM reviews WHERE user_id IS NOT NULL AND parent_asin IS NOT NULL GROUP BY user_id,parent_asin HAVING count(*)>1)') or 0,'Raw excess before exclusions and exact duplicate removal')
    DB.execute('CREATE OR REPLACE TABLE latest AS SELECT * FROM deduplicated QUALIFY row_number() OVER (PARTITION BY user_id,parent_asin ORDER BY timestamp DESC NULLS LAST,source_row)=1')
    stage('04_latest_user_product','latest')
    audit('older_or_tied_interactions_removed',scalar('SELECT (SELECT count(*) FROM deduplicated)-(SELECT count(*) FROM latest)'), 'Keep latest; source-row tie break')
    audit('missing_parent_id',scalar('SELECT count(*) FROM metadata WHERE parent_asin IS NULL'),'Exclude metadata without join key','metadata')
    audit('duplicate_parent_groups',scalar('SELECT count(*) FROM (SELECT parent_asin FROM metadata WHERE parent_asin IS NOT NULL GROUP BY 1 HAVING count(*)>1)'), 'First source line wins, including if later text is richer','metadata')
    audit('duplicate_parent_excess',scalar('SELECT count(*)-count(DISTINCT parent_asin) FROM metadata WHERE parent_asin IS NOT NULL'), 'First source line wins deterministically','metadata')
    DB.execute('CREATE OR REPLACE TABLE products AS SELECT * FROM metadata WHERE parent_asin IS NOT NULL QUALIFY row_number() OVER (PARTITION BY parent_asin ORDER BY source_row)=1')
    before = scalar('SELECT count(*) FROM latest')
    left_count = scalar('SELECT count(*) FROM latest LEFT JOIN products USING(parent_asin)')
    if not (before == left_count):
        raise ValueError('Join multiplied interaction rows')
    audit('left_join_row_count',left_count,'Asserted equal to latest-interaction row count')
    audit('unmatched_metadata_interactions',scalar('SELECT count(*) FROM latest ANTI JOIN products USING(parent_asin)'),'Exclude: no product content available')
    audit('unmatched_metadata_products',scalar('SELECT count(DISTINCT parent_asin) FROM latest ANTI JOIN products USING(parent_asin)'),'Exclude: no product content available')
    DB.execute('CREATE OR REPLACE TABLE matched AS SELECT r.* FROM latest r SEMI JOIN products p USING(parent_asin)')
    stage('05_metadata_matched','matched')
    DB.execute('CREATE OR REPLACE TABLE core AS SELECT * FROM matched')
    put('clean_built',True)

def iterative_core(prefix):
    """A unique edge table makes row degree equal to distinct-neighbor degree."""
    iteration = get(prefix+'_iteration',0)
    if get(prefix+'_done'):
        return
    while True:
        before = scalar('SELECT count(*) FROM core')
        DB.execute('BEGIN')
        DB.execute('CREATE OR REPLACE TABLE eligible_users AS SELECT user_id FROM core GROUP BY 1 HAVING count(*)>=5')
        DB.execute('CREATE OR REPLACE TABLE eligible_products AS SELECT parent_asin FROM core GROUP BY 1 HAVING count(*)>=5')
        DB.execute('CREATE OR REPLACE TABLE next_core AS SELECT c.* FROM core c SEMI JOIN eligible_users u USING(user_id) SEMI JOIN eligible_products p USING(parent_asin)')
        after = scalar('SELECT count(*) FROM next_core')
        DB.execute('CREATE OR REPLACE TABLE core AS SELECT * FROM next_core')
        iteration += 1
        stage(f'{prefix}_iteration_{iteration:02d}','core')
        put(prefix+'_iteration',iteration)
        put(prefix+'_done',before==after)
        DB.execute('COMMIT')
        if before == after:
            break

def clean_product_texts():
    """Clean each retained candidate product once, checkpointing every 500 products."""
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning
    import warnings
    warnings.filterwarnings('ignore', category=MarkupResemblesLocatorWarning)
    nltk.data.path.insert(0,str(ROOT/'nltk_data'))
    stops = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    # Fail explicitly if genuine linguistic resources are unavailable.
    if not (lemmatizer.lemmatize('children','n') == 'child'):
        raise ValueError("Validation failed: lemmatizer.lemmatize('children','n') == 'child'")
    nltk.pos_tag(['running'])
    @lru_cache(maxsize=100000)
    def lemma(token,pos):
        return lemmatizer.lemmatize(token,pos)
    DB.execute('CREATE TABLE IF NOT EXISTS text_candidates AS SELECT DISTINCT p.* FROM products p SEMI JOIN core c USING(parent_asin)')
    DB.execute('CREATE TABLE IF NOT EXISTS product_text (parent_asin VARCHAR PRIMARY KEY,cleaned_text VARCHAR,token_count BIGINT)')
    while True:
        rows = DB.execute('SELECT parent_asin,combined_text FROM text_candidates ANTI JOIN product_text USING(parent_asin) ORDER BY parent_asin LIMIT 500').fetchall()
        if not rows:
            break
        results = []
        for parent,text in rows:
            soup = BeautifulSoup(html.unescape(text or ''),'html.parser')
            for tag in soup(['script','style']):
                tag.decompose()
            text = html.unescape(soup.get_text(' ')).lower()
            # Unicode letters/digits survive; punctuation becomes a space.
            tokens = re.sub(r'[^\w\s]|_', ' ', text, flags=re.UNICODE).split()
            tagged = nltk.pos_tag(tokens)
            cleaned = []
            for token,tag in tagged:
                if token in stops:
                    continue
                pos = {'J':'a','V':'v','N':'n','R':'r'}.get(tag[:1],'n')
                value = lemma(token,pos)
                if value and value not in stops:
                    cleaned.append(value)
            results.append((parent,' '.join(cleaned),len(cleaned)))
        DB.execute('BEGIN')
        DB.executemany('INSERT INTO product_text VALUES (?,?,?)',results)
        DB.execute('COMMIT')
        n = scalar('SELECT count(*) FROM product_text')
        if n%5000==0:
            log(f'Product texts cleaned: {n:,}')
    put('text_done',True)
    if not get('empty_removed'):
        DB.execute('BEGIN')
        audit('empty_cleaned_text_products',scalar("SELECT count(*) FROM product_text WHERE cleaned_text=''"),'Exclude, then repeat iterative 5-core','products')
        audit('empty_cleaned_text_interactions',scalar("SELECT count(*) FROM core JOIN product_text USING(parent_asin) WHERE cleaned_text=''"),'Exclude before final degree validation')
        DB.execute("CREATE OR REPLACE TABLE nonempty_core AS SELECT c.* FROM core c JOIN product_text p USING(parent_asin) WHERE p.cleaned_text<>''")
        # Keep the interaction schema unchanged.
        DB.execute('CREATE OR REPLACE TABLE core AS SELECT '+','.join('c.'+k for k in REVIEW_SCHEMA)+' FROM nonempty_core c')
        stage('07_nonempty_product_text','core')
        put('empty_removed',True)
        DB.execute('COMMIT')

def output_and_validate():
    optional_columns=['product_title','description','features','categories','main_category','combined_text']
    normalized_columns=','.join(f"coalesce(p.{name},'') AS {name}" for name in optional_columns)
    DB.execute('CREATE OR REPLACE TABLE final_products AS SELECT p.source_row,p.parent_asin,'+normalized_columns+',p.record_hash,t.cleaned_text,t.token_count FROM products p JOIN product_text t USING(parent_asin) SEMI JOIN core c USING(parent_asin)')
    final = stage('09_final','core')
    # Stream the wide joined text with one thread and no global payload sort.
    # Row order is not a semantic property; source-row IDs preserve provenance.
    DB.execute('SET threads=1')
    export('SELECT user_id,parent_asin,rating,timestamp,epoch_ms(timestamp) AS review_datetime_utc,asin,verified_purchase,helpful_vote,core.source_row AS review_source_row,product_title,description,features,categories,main_category,combined_text,cleaned_text FROM core JOIN final_products USING(parent_asin)','cleaned_data.csv')
    DB.execute('SET threads=4')
    export('SELECT parent_asin,product_title,description,features,categories,main_category,combined_text,cleaned_text,token_count,source_row AS metadata_source_row FROM final_products ORDER BY parent_asin','cleaned_products.csv')
    export('SELECT * FROM counts ORDER BY stage','preprocessing_counts.csv')
    export('SELECT * FROM audit ORDER BY population,metric','data_quality_audit.csv')
    # Re-read delivered CSVs with explicit types: validation is against artifacts.
    data = str(OUT/'cleaned_data.csv')
    product = str(OUT/'cleaned_products.csv')
    # DuckDB view definitions cannot contain prepared parameters. Quote paths as SQL literals.
    data_literal = "'" + data.replace("'", "''") + "'"
    product_literal = "'" + product.replace("'", "''") + "'"
    DB.execute(f'CREATE OR REPLACE VIEW csv_data AS SELECT * FROM read_csv({data_literal},header=true,all_varchar=true,max_line_size=50000000,buffer_size=67108864)')
    DB.execute(f'CREATE OR REPLACE VIEW csv_products AS SELECT * FROM read_csv({product_literal},header=true,all_varchar=true,max_line_size=50000000,buffer_size=67108864)')
    # Parse the large interaction CSV once. Persist compact validation edges and
    # exact content-comparison flags rather than repeated copies of product text.
    DB.execute('SET threads=1')
    DB.execute("""CREATE OR REPLACE TABLE validation_edges AS
        SELECT d.user_id,d.parent_asin,try_cast(d.rating AS DOUBLE) AS rating,
        (d.user_id IS NULL OR trim(d.user_id)='' OR d.parent_asin IS NULL OR trim(d.parent_asin)='') AS missing_id,
        (d.cleaned_text IS NULL OR trim(d.cleaned_text)='') AS empty_text,
        (p.parent_asin IS NULL OR d.cleaned_text IS DISTINCT FROM p.cleaned_text
         OR d.combined_text IS DISTINCT FROM p.combined_text) AS text_mismatch
        FROM csv_data d LEFT JOIN csv_products p USING(parent_asin)""")
    DB.execute('SET threads=4')
    observed = DB.execute('SELECT count(*),count(DISTINCT user_id),count(DISTINCT parent_asin) FROM validation_edges').fetchone()
    checks = {'csv_counts_equal_database':tuple(observed)==tuple(final),
              'metadata_join_cardinality_preserved':scalar('SELECT count(*) FROM latest')==scalar('SELECT count(*) FROM latest LEFT JOIN products USING(parent_asin)'),
              'required_identifiers_present':scalar('SELECT count(*) FROM validation_edges WHERE missing_id')==0,
              'unique_user_product_pairs':scalar('SELECT count(*) FROM (SELECT user_id,parent_asin FROM validation_edges GROUP BY 1,2 HAVING count(*)<>1)')==0,
              'valid_ratings':scalar('SELECT count(*) FROM validation_edges WHERE rating IS NULL OR rating NOT IN (1,2,3,4,5)')==0,
              'nonempty_product_text':scalar('SELECT count(*) FROM validation_edges WHERE empty_text')==0,
              'unique_product_rows':scalar('SELECT count(*)=count(DISTINCT parent_asin) FROM csv_products'),
              'product_count_matches':scalar('SELECT count(*) FROM csv_products')==final[2],
              'text_consistent_with_product_table':scalar('SELECT count(*) FROM validation_edges WHERE text_mismatch')==0}
    min_user = scalar('SELECT min(n) FROM (SELECT count(*) n FROM validation_edges GROUP BY user_id)')
    min_product = scalar('SELECT min(n) FROM (SELECT count(*) n FROM validation_edges GROUP BY parent_asin)')
    checks['minimum_user_degree_5'] = min_user is not None and min_user>=5
    checks['minimum_product_degree_5'] = min_product is not None and min_product>=5
    count_rows = list(csv.DictReader((VALIDATION/'preprocessing_counts.csv').open(encoding='utf-8')))
    final_row = next(r for r in count_rows if r['stage']=='09_final')
    checks['count_csv_consistent'] = tuple(int(final_row[k]) for k in ['interactions','users','products'])==tuple(observed)
    with (VALIDATION/'data_quality_audit.csv').open(encoding='utf-8',newline='') as handle:
        audit_rows=list(csv.DictReader(handle))
    checks['audit_csv_matches_database'] = [(r['population'],r['metric'],int(r['count']),r['action']) for r in audit_rows] == DB.execute('SELECT * FROM audit ORDER BY population,metric').fetchall()
    validation = {'checks':checks,'all_passed':all(checks.values()),'interactions':observed[0], 'users':observed[1],'products':observed[2],
                  'minimum_user_degree':min_user,'minimum_product_degree':min_product,
                  'small_result_warning':final[0]<1000 or final[1]<100 or final[2]<100}
    write_json('validation_results.json',validation)
    # An empty result has no observed minimum degrees. All other checks still apply.
    if final[0] == 0:
        if not (all(value for key,value in checks.items() if key not in ('minimum_user_degree_5','minimum_product_degree_5'))):
            raise ValueError(validation)
    else:
        if not (validation['all_passed']):
            raise ValueError(validation)
    log('CSV validation complete: '+json.dumps(validation))
    return validation

def eda_and_report(validation):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'figure.dpi':140,'savefig.dpi':180,'font.size':10})
    DB.execute('CREATE OR REPLACE TABLE eda_ratings AS SELECT \'raw\' AS population,rating,count(*) AS interactions FROM reviews GROUP BY rating UNION ALL SELECT \'final\',rating,count(*) FROM core GROUP BY rating')
    export('SELECT * FROM eda_ratings ORDER BY population,rating','rating_distribution.csv')
    export("SELECT 'raw' AS population,year(epoch_ms(timestamp)) AS year,count(*) AS interactions FROM reviews WHERE timestamp BETWEEN 0 AND 1696118400000 GROUP BY 2 UNION ALL SELECT 'final',year(epoch_ms(timestamp)),count(*) FROM core WHERE timestamp BETWEEN 0 AND 1696118400000 GROUP BY 2 ORDER BY 1,2",'yearly_reviews.csv')
    export("SELECT 'raw' AS population,'user' AS entity,degree,count(*) AS entities FROM (SELECT count(*) degree FROM reviews WHERE user_id IS NOT NULL AND parent_asin IS NOT NULL GROUP BY user_id) GROUP BY degree UNION ALL SELECT 'raw','product',degree,count(*) FROM (SELECT count(*) degree FROM reviews WHERE user_id IS NOT NULL AND parent_asin IS NOT NULL GROUP BY parent_asin) GROUP BY degree UNION ALL SELECT 'final','user',degree,count(*) FROM (SELECT count(*) degree FROM core GROUP BY user_id) GROUP BY degree UNION ALL SELECT 'final','product',degree,count(*) FROM (SELECT count(*) degree FROM core GROUP BY parent_asin) GROUP BY degree",'degree_distribution.csv')
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for ax,pop in zip(axes,['raw','final']):
        rows=DB.execute('SELECT rating,interactions FROM eda_ratings WHERE population=? AND rating IS NOT NULL ORDER BY rating',[pop]).fetchall()
        ax.bar([r[0] for r in rows],[r[1] for r in rows],color='#236b8e')
        ax.set(title=pop.capitalize()+' rating distribution',xlabel='Rating (stars)',ylabel='Interactions',xticks=[1,2,3,4,5])
        if pop=='raw':
            invalid=scalar('SELECT count(*) FROM reviews WHERE rating IS NULL OR rating NOT IN (1,2,3,4,5)')
            ax.set_xticks(sorted({1,2,3,4,5}|{r[0] for r in rows}))
            ax.text(0.03,0.95,f'Invalid ratings: {invalid:,}',transform=ax.transAxes,va='top',fontsize=9)
        ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
    fig.tight_layout(); fig.savefig(REPORT/'figures/rating_distribution.png'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4))
    yearly=list(csv.DictReader((REPORT/'yearly_reviews.csv').open()))
    for pop in ['raw','final']:
        rows=[r for r in yearly if r['population']==pop]
        ax.plot([int(r['year']) for r in rows],[int(r['interactions']) for r in rows],label=pop.capitalize())
    ax.set(title='Review activity over time (UTC)',xlabel='Year',ylabel='Interactions',yscale='log'); ax.legend()
    fig.tight_layout(); fig.savefig(REPORT/'figures/yearly_reviews.png'); plt.close(fig)
    degree=list(csv.DictReader((REPORT/'degree_distribution.csv').open()))
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,entity in zip(axes,['user','product']):
        for pop in ['raw','final']:
            rows=[r for r in degree if r['population']==pop and r['entity']==entity]
            ax.scatter([int(r['degree']) for r in rows],[int(r['entities']) for r in rows],s=8,label=pop.capitalize())
        ax.set(title=entity.capitalize()+' activity distribution',xlabel='Interactions per '+entity,ylabel='Number of '+entity+'s',xscale='log',yscale='log');ax.legend()
    fig.tight_layout();fig.savefig(REPORT/'figures/degree_distribution.png');plt.close(fig)
    lengths=[r[0] for r in DB.execute('SELECT token_count FROM final_products').fetchall()]
    fig,ax=plt.subplots(figsize=(8,4));ax.hist(lengths,bins=60,color='#236b8e');ax.set(title='Cleaned product text length',xlabel='Tokens per product',ylabel='Products',yscale='log')
    fig.tight_layout();fig.savefig(REPORT/'figures/product_text_lengths.png');plt.close(fig)
    export('SELECT token_count,count(*) AS products FROM final_products GROUP BY 1 ORDER BY 1','product_text_lengths.csv')
    raw=DB.execute("SELECT interactions,users,products FROM counts WHERE stage='01_raw_reviews'").fetchone()
    final=(validation['interactions'],validation['users'],validation['products'])
    dates=DB.execute('SELECT min(timestamp),max(timestamp),min(epoch_ms(timestamp))::VARCHAR,max(epoch_ms(timestamp))::VARCHAR FROM reviews').fetchone()
    final_dates=DB.execute('SELECT min(epoch_ms(timestamp))::VARCHAR,max(epoch_ms(timestamp))::VARCHAR FROM core').fetchone()
    metadata=scalar('SELECT count(*) FROM metadata')
    metrics={(p,m):c for p,m,c in DB.execute('SELECT population,metric,count FROM audit').fetchall()}
    counts=DB.execute('SELECT * FROM counts ORDER BY stage').fetchall()
    ratings={pop:DB.execute('SELECT rating,interactions FROM eda_ratings WHERE population=? ORDER BY rating',[pop]).fetchall() for pop in ['raw','final']}
    five_star_percent = {pop:100*sum(n for r,n in rows if r==5)/sum(n for _,n in rows) if rows else 0
                         for pop,rows in ratings.items()}
    peak_years = {pop:max((r for r in yearly if r['population']==pop),key=lambda r:int(r['interactions']),default=None)
                  for pop in ['raw','final']}
    text_stats=DB.execute('SELECT min(token_count),median(token_count),avg(token_count),max(token_count) FROM final_products').fetchone()
    import importlib.metadata
    environment={'packages':{name:importlib.metadata.version(name) for name in ['duckdb','nltk','matplotlib','psutil','beautifulsoup4']},
                 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 'linguistic_resource_files':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                                              for p in (ROOT/'nltk_data').rglob('*.zip')}}
    write_json('environment.json',environment)
    density=final[0]/(final[1]*final[2]) if final[1]*final[2] else 0
    summary={'raw':dict(zip(['interactions','users','products'],raw)),'final':dict(zip(['interactions','users','products'],final)),
             'metadata_records':metadata,'raw_timestamp_min_ms':dates[0],'raw_timestamp_max_ms':dates[1],
             'raw_date_range_utc':dates[2:],'final_date_range_utc':final_dates,'density':density,
             'retained_interaction_fraction':final[0]/raw[0], 'ratings':ratings,
             'timestamp_unit':'Unix milliseconds; verified from primary dataset paper and local magnitude/range',
             'text_length_summary':text_stats,'five_star_percent':five_star_percent,'peak_years':peak_years}
    write_json('eda_summary.json',summary)
    stage_labels={'01_raw_reviews':'Raw reviews','02_valid_ids_and_ratings':'Valid IDs and ratings',
                  '03_exact_duplicates_removed':'Full-record deduplication','04_latest_user_product':'Latest interaction per pair',
                  '05_metadata_matched':'Metadata matched','07_nonempty_product_text':'Nonempty product text','09_final':'Final validated data'}
    def report_stage(stage_name):
        if stage_name in stage_labels:
            return stage_labels[stage_name]
        iteration=int(stage_name.rsplit('_',1)[1])
        return ('Preliminary' if stage_name.startswith('06_') else 'Final')+f' core, pass {iteration}'
    table='\n'.join(f'| {report_stage(s)} | {n:,} | {u:,} | {p:,} |' for s,n,u,p in counts)
    rating_counts = {pop: dict(rows) for pop, rows in ratings.items()}
    stars = sorted(set(rating_counts['raw']) | set(rating_counts['final']), key=lambda v: (v is None, v))
    star_table = '\n'.join(f"| {star if star is not None else 'Missing'} | {rating_counts['raw'].get(star, 0):,} | {rating_counts['final'].get(star, 0):,} |" for star in stars)
    size_note = 'The final sample is small or empty.' if validation['small_result_warning'] else ''
    description=f'''# Office Products: Data preprocessing and exploratory analysis

We counted **{raw[0]:,} reviews** from **{raw[1]:,} users** across **{raw[2]:,} parent products**. A parent product groups variants such as different sizes of the same item. The product information file contains {metadata:,} records. The earliest and latest reviews were on {dates[2]} and {dates[3]} UTC. We converted the timestamps from Unix milliseconds. Section 2.1 of the dataset paper describes their precision.

## From reviews to interactions

| Stage | Interactions | Users | Parent products |
|---|---:|---:|---:|
{table}

We checked that each review had a user ID, a parent product ID, and a whole-number rating from 1 to 5. We found {metrics[('reviews','missing_required_ids')]:,} reviews with a missing ID and {metrics[('reviews','invalid_rating')]:,} with an invalid or missing rating.

We compared complete records to find exact copies. We sorted the field names, kept list entries in their original order, and used SHA-256 to locate possible copies. We then compared all fields before removing {metrics[('reviews','exact_duplicates_removed_after_validity')]:,} extra records. After this step, {metrics[('reviews','repeated_user_product_groups')]:,} user–product pairs still had several reviews. Keeping the latest review for each pair removed another {metrics[('reviews','older_or_tied_interactions_removed')]:,} interactions. We gave known dates priority over missing dates and used the first line in the file when dates were equal.

We kept one metadata record per parent ID. If an ID appears more than once, the first record in file order is used. We found {metrics[('metadata','duplicate_parent_excess')]:,} extra records with repeated IDs. We checked that joining the files did not add interaction rows. The number of interactions without a metadata match was {metrics[('reviews','unmatched_metadata_interactions')]:,}. We treated missing optional text as empty.

## Product text and filtering

We kept users who reviewed at least five different products and products with reviews from at least five different users. Removing a product can leave a user with fewer than five products. We therefore repeated both checks until the counts stopped changing.

We combined the product title, description, features, category path, and main category in `combined_text`. We cleaned this text once per remaining product. Beautiful Soup removed HTML tags, scripts, and styles. We converted letters to lowercase and replaced punctuation with spaces. NLTK identified each word’s part of speech. We removed common English words (stopwords) and used WordNet to find the base form of each remaining word. For example, *children* becomes *child*. We checked for stopwords again and saved the result in `cleaned_text`. We removed products with empty cleaned text ({metrics[('products','empty_cleaned_text_products')]:,}) and repeated the activity checks.

We used the NLTK resources `stopwords`, `wordnet`, and `averaged_perceptron_tagger_eng`. Short titles give the tagger little context. Brands and words in other languages may have no entry in the English dictionary. Removing punctuation can split model numbers and decimal measurements. Removing a word such as *not* can change the meaning of a phrase.

## What changed after filtering?

| Stars | Raw reviews | Final interactions |
|---:|---:|---:|
{star_table}

Five-star ratings made up {five_star_percent['raw']:.2f}% of the original reviews and {five_star_percent['final']:.2f}% of the final interactions, a change of {five_star_percent['final']-five_star_percent['raw']:+.2f} percentage points. The year with the most reviews was {peak_years['raw']['year'] if peak_years['raw'] else 'unavailable'} in the original data and {peak_years['final']['year'] if peak_years['final'] else 'unavailable'} in the final data. The first and last years cover only part of a calendar year.

The final data contain **{final[0]:,} interactions**, **{final[1]:,} users**, and **{final[2]:,} products**. This is {100*final[0]/raw[0]:.2f}% of the original reviews. Only {100*density:.4f}% of all possible user–product pairs in the final data have a review. Final review dates range from {final_dates[0]} to {final_dates[1]} UTC. The median product text length was {text_stats[1]} words after cleaning. The higher share of five-star ratings describes the selected users and products. It does not show that individual users changed their ratings.

## Interpreting the selected sample

The 5-core filter uses the full review history before the train/test split. For example, a user's fifth review may occur in the test period but still determine whether the user is included. The same rule selects frequently reviewed products. A chronological split preserves the order of the retained reviews, but this earlier selection can still introduce temporal selection bias.

## Validation

We read the CSV files again and checked for repeated pairs, invalid ratings, and empty product text. We also checked that every interaction had the same text as its product record. The observed minimum was {validation['minimum_user_degree']} products per user and {validation['minimum_product_degree']} users per product. The [validation results](../validation/validation_results.json) and [quality audit](../validation/data_quality_audit.csv) give the full checks and counts. {size_note}

## Primary sources

- Dataset schema and parent-product join semantics: https://amazon-reviews-2023.github.io/
- Timestamp precision: Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, Section 2.1, https://arxiv.org/html/2403.03952v1
- Stopwords and WordNet: https://www.nltk.org/data.html and https://www.nltk.org/howto/wordnet.html
'''
    description += '\n## Figures\n\n- [Star ratings before and after preprocessing](figures/rating_distribution.png)\n- [Annual review counts in UTC. The first and last years have partial coverage](figures/yearly_reviews.png)\n- [User and product activity before and after filtering](figures/degree_distribution.png)\n- [Distribution of cleaned text lengths across retained products](figures/product_text_lengths.png)\n'
    (REPORT/'EDA_summary.md').write_text(description,encoding='utf-8')
    latex_rows='\n'.join(report_stage(s)+f' & {n:,} & {u:,} & {p:,} '+r'\\' for s,n,u,p in counts)
    if final[0]:
        degree_result = f"The minimum user and product degrees are {validation['minimum_user_degree']} and {validation['minimum_product_degree']}, respectively."
    else:
        degree_result = "The core is empty. Minimum degrees are undefined."
    latex=rf'''% Include graphicx and url (or hyperref) in the IEEE paper preamble.
\section{{Dataset Description}}
We studied Office Products in Amazon Reviews 2023, a dataset introduced by Hou et al.\footnote{{\url{{https://arxiv.org/abs/2403.03952}}}} The review file contains {raw[0]:,} reviews from {raw[1]:,} users across {raw[2]:,} parent products. A parent product groups variants such as different sizes of the same item. The metadata file contains {metadata:,} records. We used the parent ID to link each review to product information. The reviews cover {dates[2]} to {dates[3]} UTC. We checked the timestamp unit using Section 2.1 of the dataset paper and the values in the review file. Converting the values from Unix milliseconds gave these dates.

\section{{Preprocessing}}
We read the files in batches of 50,000 lines and stored each batch in DuckDB on disk. We limited database queries to 2 GB of memory. Saving progress after each batch allowed the process to continue after an interruption.

We kept reviews with both required IDs and a whole-number rating from 1 to 5. The number of invalid or missing ratings was {metrics[('reviews','invalid_rating')]:,}. We used a hash to find possible duplicate records, then compared all fields. This removed {metrics[('reviews','exact_duplicates_removed_after_validity')]:,} extra copies. Next, we kept the most recent review for each user and parent product. We gave known dates priority over missing dates. When two dates were equal, we kept the earlier line in the file. This step removed another {metrics[('reviews','older_or_tied_interactions_removed')]:,} interactions from {metrics[('reviews','repeated_user_product_groups')]:,} repeated pairs.

We kept the first metadata record for each parent ID. We checked that joining reviews to metadata did not increase the row count. The number of interactions without a match was {metrics[('reviews','unmatched_metadata_interactions')]:,}. We treated missing optional text as empty and used only the product fields to build the text.

We applied two rules. Each user needed at least five different products, and each product needed reviews from at least five different users. Removing a user or product can cause others to fall below five. We repeated both checks until the counts stopped changing.

For each remaining product, we combined the title, description, features, category path, and main category in \texttt{{combined\_text}}. We removed HTML tags, scripts, and styles, converted the text to lowercase, and replaced punctuation with spaces. We used NLTK to identify each word's part of speech and remove common English words. WordNet used the part of speech to find each word's base form. We stored the result in \texttt{{cleaned\_text}}. Short titles can make a word's role hard to identify. Removing punctuation can also split model numbers. We cleaned the text once per product, removed products with empty text ({metrics[('products','empty_cleaned_text_products')]:,} products), and checked both activity rules again.

\begin{{table}}[t]
\centering
\caption{{Measured preprocessing counts (parent products).}}
\label{{tab:preprocessing}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{lrrr}}
\hline
Stage & Interactions & Users & Products \\
\hline
{latex_rows}
\hline
\end{{tabular}}}}
\end{{table}}

The final data contain {final[0]:,} interactions from {final[1]:,} users across {final[2]:,} products. This represents {100*final[0]/raw[0]:.2f}\% of the original reviews. {degree_result} We checked the exported files for valid ratings, unique user--product pairs, and complete product text. We also checked the counts in Table~\ref{{tab:preprocessing}} against the exported CSV. The 5-core filter uses the full review history before the train/test split. For example, a user's fifth review may occur in the test period but still determine whether the user is included. The same rule selects frequently reviewed products. A chronological split preserves the order of the retained reviews, but this earlier selection can still introduce temporal selection bias.
'''
    latex += '\n% Compile from the directory containing report/.\n\\begin{figure}[tbp]\n\\centering\n\\includegraphics[width=\\columnwidth]{report/figures/rating_distribution.png}\n\\caption{Star ratings before and after preprocessing.}\n\\label{fig:office-rating-distribution}\n\\end{figure}\n\\begin{figure}[tbp]\n\\centering\n\\includegraphics[width=\\columnwidth]{report/figures/yearly_reviews.png}\n\\caption{Annual review counts in UTC. The first and last years have partial coverage.}\n\\label{fig:office-yearly-reviews}\n\\end{figure}\n\\begin{figure}[tbp]\n\\centering\n\\includegraphics[width=\\columnwidth]{report/figures/degree_distribution.png}\n\\caption{User and product activity before and after filtering.}\n\\label{fig:office-degree-distribution}\n\\end{figure}\n\\begin{figure}[tbp]\n\\centering\n\\includegraphics[width=\\columnwidth]{report/figures/product_text_lengths.png}\n\\caption{Distribution of cleaned text lengths across retained products.}\n\\label{fig:office-product-text-lengths}\n\\end{figure}\n'
    (REPORT/'report_sections.tex').write_text(latex,encoding='utf-8')
    # Verify that every generated LaTeX count row is drawn from the exported CSV.
    delivered=list(csv.DictReader((VALIDATION/'preprocessing_counts.csv').open()))
    if not ([(r['stage'],int(r['interactions']),int(r['users']),int(r['products'])) for r in delivered]==counts):
        raise ValueError("Validation failed: [(r['stage'],int(r['interactions']),int(r['users']),int(r['products'])) for r in delivered]==counts")
    # Compare the saved table row by row, including labels and order.
    saved_tex = (REPORT/'report_sections.tex').read_text(encoding='utf-8')
    pattern = r'^([^&\n]+?) & ([\d,]+) & ([\d,]+) & ([\d,]+) \\\\$'
    actual_rows = re.findall(pattern, saved_tex, flags=re.MULTILINE)
    expected_rows = [(report_stage(row['stage']), *(format(int(row[k]), ',d')
                      for k in ('interactions', 'users', 'products'))) for row in delivered]
    if actual_rows != expected_rows:
        raise ValueError('Saved LaTeX table differs from the stage counts CSV.')
    validation['checks']['latex_counts_match_csv']=True
    validation['all_passed']=all(validation['checks'].values())
    write_json('validation_results.json',validation)
    put('complete',True)
    log('EDA, English report, and report-to-CSV validation complete.')

def main():
    preflight()
    ingest('reviews'); ingest('metadata')
    verify_duplicate_hashes('reviews'); verify_duplicate_hashes('metadata')
    build_clean()
    iterative_core('06_preliminary_core')
    clean_product_texts()
    iterative_core('08_final_core')
    result=output_and_validate()
    eda_and_report(result)
    DB.execute('CHECKPOINT')
    DB.close()

if __name__=='__main__':
    main()
