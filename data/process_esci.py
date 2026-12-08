"""Build query-slate Parquet files from Amazon ESCI or tasksource/esci.

Run `python -m data.process_esci` from the project root with Drive mounted.
The defaults live in configs/esci.json. Output files contain one full slate
per query, and manifest.json records the settings, exclusions, and counts.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from hashlib import blake2b
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unicodedata
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from configs.esci import DEFAULT_CONFIG_PATH, LOG_LEVELS, EsciConfig, load_esci_config
from project_logging import LOGGER, ProgressLogger, configure_logging

if TYPE_CHECKING:
    from datasets import DatasetDict


# These columns define the ESCI schema required to assemble a query slate.
EXAMPLE_COLUMNS = ["product_locale", "query_id", "query", "product_id", "esci_label"]


@dataclass(slots=True)
class Candidate:
    """Store one product judgment within a query slate.

    ``label`` carries the short ESCI code, such as ``E`` for Exact. Gains are
    derived from configuration when a labeled split is written. For the joined
    Hugging Face input, ``product_text`` comes from this row's metadata. With
    separate Amazon files, the writer gets that text from the product catalog.
    """

    product_id: str
    label: str
    product_text: str | None = None


@dataclass
class Slate:
    """Keep all candidates for one locale and query ID together.

    ``query`` retains the original text for export, while ``normalized_query``
    is the comparison key used for split assignment and overlap checks. The
    reader stores source split membership outside the slate and appends each
    candidate in the order it appeared in that source split.
    """

    locale: str
    query_id: int | str
    query: str
    normalized_query: str
    candidates: list[Candidate]


def normalize_query(query: str) -> str:
    """Build a comparison key for identifying duplicate query texts.

    Unicode NFKC normalizes compatible characters, case folding handles case
    differences, and whitespace collapses to single spaces. Accents and
    punctuation are retained. The processor exports the original query text.

    >>> normalize_query("  ＣＡＦÉ   MOLIDO ")
    'café molido'
    """
    return " ".join(unicodedata.normalize("NFKC", query).casefold().split())


def product_serializer(config: EsciConfig) -> Callable[..., str]:
    """Return a formatter for the fields and display names in the run config.

    The caller passes attribute values in ``config.product_fields`` order. The
    formatter collapses whitespace, omits missing and blank fields, and writes
    each remaining field on its own line. A bounded cache reuses formatted text
    when the same metadata appears in multiple input rows.
    """
    field_names = tuple(config.product_fields.values())

    @lru_cache(maxsize=config.product_text_cache_size)
    def format_text(*values: str | None) -> str:
        """Format one row's ordered values as newline-delimited product text.

        For fields named ``Title`` and ``Brand``, the values ``(" Trail  Shoe ",
        None)`` yield ``"Title: Trail Shoe"``. An empty row yields an empty string.
        """
        cleaned = (" ".join((value or "").split()) for value in values)
        return "\n".join(
            f"{name}: {value}" for name, value in zip(field_names, cleaned) if value
        )

    return format_text


def read_slates(batches: Iterable[pa.RecordBatch | pa.Table], config: EsciConfig,
                *, inline_products: bool = False,
                total_rows: int | None = None) -> dict[str, dict[tuple[str, int | str], Slate]]:
    """Read Arrow batches into train and test dictionaries keyed by locale and ID.

    Keep rows for the configured locales and release flag. Both readers supply
    a ``split`` column. Set ``inline_products`` for the Hugging Face rows so
    product fields travel with each judgment. Normalize full label names to
    ESCI codes and accumulate every candidate, including queries whose rows
    span multiple batches. ``total_rows`` is the input size before filtering
    and is used for progress reporting. Malformed rows or inconsistent query
    text for the same locale, split, and ID raise ``ValueError``.
    """
    slates = {"train": {}, "test": {}}
    columns = [*EXAMPLE_COLUMNS, "split"]
    if inline_products:
        columns.extend(config.product_fields)
    locales = pa.array(list(config.split_rules))
    format_text = product_serializer(config)
    progress = ProgressLogger("Reading ESCI judgments", "rows", total=total_rows,
                              interval=config.progress_interval_seconds)
    kept_rows = 0
    for batch in batches:
        # Filter in Arrow before converting rows to Python for slate assembly.
        in_locale = pc.is_in(batch["product_locale"], value_set=locales)
        in_release = pc.equal(pc.cast(batch[config.release_flag], pa.int64()), 1)
        rows = batch.filter(pc.and_(in_locale, in_release)).select(columns).to_pydict()
        kept_rows += len(rows["query_id"])
        for locale, query_id, query, product_id, label, split, *attributes in zip(*(rows[name] for name in columns)):
            label = config.label_codes.get(label, label)
            if (split not in slates or query_id is None or not query
                    or not product_id or label not in config.gains):
                raise ValueError(f"Invalid ESCI example for {locale}/{query_id}/{product_id}")

            key = (locale, query_id)
            slate = slates[split].get(key)
            if slate is None:
                normalized_query = normalize_query(query)
                if not normalized_query:
                    raise ValueError(f"Blank query for {locale}/{query_id}")
                slate = slates[split][key] = Slate(locale, query_id, query, normalized_query, [])
            elif slate.query != query:
                raise ValueError(f"Query ID {locale}/{query_id} has inconsistent text in {split}")
            # The joined release can supply different metadata on repeated product
            # IDs. Keep the text attached to the judgment that supplied it.
            product_text = (format_text(*attributes) or None) if attributes else None
            slate.candidates.append(Candidate(product_id, label, product_text))
        progress.advance(batch.num_rows)
    progress.finish()
    LOGGER.info("Grouped %s judgments into %s source train queries and %s source test queries",
                f"{kept_rows:,}", f"{len(slates['train']):,}", f"{len(slates['test']):,}")
    return slates


def choose_training_groups(slates: list[Slate], count: int, seed: int, locale: str) -> set[str]:
    """Return the normalized query keys selected for one market's training pool.

    ``slates`` contains one entry per eligible query ID. IDs with the same
    normalized text form a single allocation group. For example, if two IDs
    normalize to ``running shoes``, selecting that key uses two places in the
    quota. A seeded order makes membership reproducible. The processor tries
    to fill the quota greedily, then searches reachable counts if needed. If
    no combination of whole groups reaches ``count``, raise ``ValueError``.
    """
    if count == 0:
        return set()

    sizes: dict[str, int] = defaultdict(int)
    for slate in slates:
        sizes[slate.normalized_query] += 1

    def split_order(query: str) -> bytes:
        """Hash the seed, locale, and normalized text into a stable sorting key."""
        return blake2b(f"{seed}\0{locale}\0{query}".encode(), digest_size=16).digest()

    # A seeded hash makes membership independent of row order and Arrow batch boundaries.
    ordered = sorted(sizes, key=lambda query: (split_order(query), query))
    # Hold some single-ID groups in reserve so they can fill the gap left when
    # the next multi-ID group would exceed the remaining quota.
    singletons = [query for query in ordered if sizes[query] == 1]
    reserve_size = min(len(singletons), max(sizes.values()) - 1)
    reserved = singletons[len(singletons) - reserve_size:]
    reserved_set = set(reserved)

    remaining = count
    selected = set()
    for query in [query for query in ordered if query not in reserved_set] + reserved:
        if sizes[query] <= remaining:
            selected.add(query)
            remaining -= sizes[query]
        if remaining == 0:
            return selected

    # With too few single-ID groups, try every reachable total up to the quota.
    # Bit n tracks whether n IDs can be selected using the groups seen so far.
    # Record the first group that reached a total so we can recover the selection.
    LOGGER.debug("Searching for an exact quota of %s queries for %s using whole text groups", count, locale)
    reachable = 1  # Bit zero represents the empty selection.
    mask = (1 << (count + 1)) - 1
    last_group: dict[int, str] = {}
    for query in ordered:
        new_counts = (reachable << sizes[query]) & mask & ~reachable
        reachable |= new_counts
        while new_counts:
            bit = new_counts & -new_counts
            last_group[bit.bit_length() - 1] = query
            new_counts ^= bit
        if count in last_group:
            selected = set()
            remaining = count
            while remaining:
                group = last_group[remaining]
                selected.add(group)
                remaining -= sizes[group]
            return selected

    raise ValueError(f"Cannot assign exactly {count} {locale} train queries with duplicate texts grouped")


def split_slates(slates: dict, config: EsciConfig, seed: int) -> tuple[dict, dict]:
    """Allocate training-derived pools and return split membership and exclusions.

    The input contains source train and test slates grouped by locale and ID.
    Exclude any training group with a test ID in the same locale or normalized
    text matching a test query in any configured locale. Apply each market's
    ``SplitRule`` to the eligible training IDs and keep the source test slates.

    Return ``(splits, excluded)``. ``splits`` maps locale and output split to
    slates. ``excluded`` records the number of train queries and candidate
    pairs held back per locale. Raise ``ValueError`` if the test pool is
    missing, a quota cannot be filled, or an overlap remains after assignment.
    """
    LOGGER.info("Checking for test overlap and allocating query splits")
    official_train, official_test = slates["train"], slates["test"]
    # Check normalized text across markets because source training can otherwise
    # expose a query that will later appear in target-market evaluation.
    test_texts = {slate.normalized_query for slate in official_test.values()}
    # If an official ID crosses the boundary, hold back its whole text group too.
    excluded_texts = test_texts | {
        official_train[key].normalized_query for key in official_train.keys() & official_test.keys()
    }
    splits, excluded = {}, {}
    for locale, rule in config.split_rules.items():
        train = [slate for slate in official_train.values() if slate.locale == locale]
        test = [slate for slate in official_test.values() if slate.locale == locale]
        held_back = [slate for slate in train if slate.normalized_query in excluded_texts]
        eligible = [slate for slate in train if slate.normalized_query not in excluded_texts]
        count = rule.training_count(len(eligible))
        if not test or count > len(eligible):
            raise ValueError(
                f"{locale} has {len(eligible)} eligible training and {len(test)} test queries. "
                f"The split requires {count} training queries and a source test set."
            )

        selected = choose_training_groups(eligible, count, seed, locale)
        remainder = rule.remainder
        splits[locale] = {"train": [], remainder: [], "test": test}
        for slate in eligible:
            destination = "train" if slate.normalized_query in selected else remainder
            splits[locale][destination].append(slate)
        excluded[locale] = {"queries": len(held_back),
                            "pairs": sum(len(slate.candidates) for slate in held_back)}

        # Several query IDs may share normalized text inside a pool. An ID or
        # normalized text appearing in two pools indicates a split error.
        seen_texts = set()
        seen_ids = set()
        for group in splits[locale].values():
            texts = {slate.normalized_query for slate in group}
            ids = {slate.query_id for slate in group}
            if len(ids) != len(group) or seen_ids & ids or seen_texts & texts:
                raise ValueError(f"Overlapping split assignment for {locale}")
            seen_ids.update(ids)
            seen_texts.update(texts)
        if any(slate.normalized_query in test_texts for slate in eligible):
            raise ValueError(f"An official test query leaked into the {locale} training pools")
        LOGGER.info("Allocated %s queries (%s train, %s %s, %s test, %s excluded for test overlap)",
                    locale.upper(), f"{count:,}", f"{len(splits[locale][remainder]):,}", remainder,
                    f"{len(test):,}", f"{len(held_back):,}")
    return splits, excluded


def load_product_text(products: pq.ParquetFile, splits: dict,
                      config: EsciConfig) -> dict[tuple[str, str], str | None]:
    """Build a product text lookup for candidates from the separate Amazon files.

    Keys are ``(locale, product_id)`` because one product may have different
    metadata across markets. The lookup includes every referenced product key.
    An unmatched key has a ``None`` value so export can keep its candidate and
    count the missing metadata. If repeated catalog rows for the same key
    produce conflicting text, raise ``ValueError``.
    """
    progress = ProgressLogger("Scanning Amazon product metadata", "rows", total=products.metadata.num_rows,
                              interval=config.progress_interval_seconds)
    # Keep a key for every exported candidate. A missing row stays visible in
    # evaluation as a candidate with empty text and is counted in the manifest.
    catalog = {
        (slate.locale, candidate.product_id): None
        for locale_splits in splits.values()
        for group in locale_splits.values()
        for slate in group
        for candidate in slate.candidates
    }
    columns = ["product_locale", "product_id", *config.product_fields]
    format_text = product_serializer(config)
    for batch in products.iter_batches(columns=columns, batch_size=config.read_batch_size):
        rows = batch.to_pydict()
        for locale, product_id, *values in zip(*(rows[name] for name in columns)):
            key = (locale, product_id)
            if key not in catalog:
                continue
            text = format_text(*values)
            # Accept repeated identical rows. Conflicting rows would make the
            # metadata depend on catalog order and may alter relevance scoring.
            if catalog[key] is not None and catalog[key] != text:
                raise ValueError(f"Conflicting product metadata for {locale}/{product_id}")
            catalog[key] = text
        progress.advance(batch.num_rows)
    progress.finish()
    return catalog


def write_slates(path: Path, slates: list[Slate], query_id_type: pa.DataType,
                 config: EsciConfig, catalog: dict | None) -> dict:
    """Write one Parquet row per slate and return counts for the manifest.

    Preserve the query ID's source type and each slate's candidate order.
    Use inline text when ``catalog`` is ``None`` and look up text by locale
    and product ID when a catalog is provided. The ``pseudo_train.parquet``
    schema includes product ID and text only. Labeled splits also carry ESCI
    codes and configured gains. Return query, pair, and missing-metadata counts.
    """
    # Leave judgments out of the pseudo-labeling input at the schema level so
    # they cannot reach the teacher through an accidental column selection.
    labeled = path.stem != "pseudo_train"
    fields = [("product_id", pa.string()), ("product_text", pa.string())]
    if labeled:
        fields.extend([("esci_label", pa.string()), ("gain", pa.float64())])
    schema = pa.schema([
        ("locale", pa.string()), ("query_id", query_id_type), ("query", pa.string()),
        ("products", pa.list_(pa.struct(fields))),
    ])
    counts = {"queries": len(slates), "pairs": 0, "pairs_missing_product_metadata": 0}
    split_name = f"{path.parent.name}/{path.stem}"
    progress = ProgressLogger(f"Writing {split_name}", "queries", total=len(slates),
                              interval=config.progress_interval_seconds)
    batch = []
    with pq.ParquetWriter(path, schema, compression=config.compression) as writer:
        for slate in sorted(slates, key=lambda slate: slate.query_id):
            products = []
            for candidate in slate.candidates:
                text = candidate.product_text if catalog is None else catalog[slate.locale, candidate.product_id]
                counts["pairs_missing_product_metadata"] += text is None
                product = {"product_id": candidate.product_id, "product_text": text or ""}
                if labeled:
                    product.update(esci_label=candidate.label, gain=config.gains[candidate.label])
                products.append(product)
            counts["pairs"] += len(products)
            batch.append({"locale": slate.locale, "query_id": slate.query_id,
                          "query": slate.query, "products": products})
            if len(batch) == config.write_batch_size:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                progress.advance(len(batch))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))
            progress.advance(len(batch))
    progress.finish()
    if counts["pairs_missing_product_metadata"]:
        LOGGER.warning("%s has %s candidate pairs with missing product metadata", split_name,
                       f"{counts['pairs_missing_product_metadata']:,}")
    return counts


def publish_splits(output_dir: Path, splits: dict, excluded: dict, query_id_type: pa.DataType,
                   config: EsciConfig, *, source: str, seed: int, catalog: dict | None = None) -> dict:
    """Publish all per-locale Parquet files and the manifest as one directory.

    Write files such as ``us/train.parquet`` into a temporary sibling directory
    and move the completed result to ``output_dir``. The destination should be
    a new path. Return the same manifest written to disk, including source ID,
    effective seed, configured rules, split counts, and leakage exclusions.
    """
    manifest = {
        "source": source,
        "seed": seed,
        "esci_version": config.release,
        "release_flag": config.release_flag,
        "split_rules": {locale: asdict(rule) for locale, rule in config.split_rules.items()},
        "gains": config.gains,
        "label_codes": config.label_codes,
        "product_fields": config.product_fields,
        "excluded_train_due_to_test_overlap": excluded,
        "splits": {},
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Staging Parquet splits for %s", output_dir)
    # Stage on the same filesystem as the destination so a failed write leaves
    # no partial published dataset and completed files can be moved together.
    with TemporaryDirectory(prefix=".esci-", dir=output_dir.parent) as temp_dir:
        staging = Path(temp_dir) / "dataset"
        for locale, groups in splits.items():
            (staging / locale).mkdir(parents=True)
            manifest["splits"][locale] = {
                split: write_slates(staging / locale / f"{split}.parquet", group,
                                    query_id_type, config, catalog)
                for split, group in groups.items()
            }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        LOGGER.info("Publishing completed output to %s", output_dir)
        staging.rename(output_dir)
    LOGGER.info("Published ESCI dataset and manifest at %s", output_dir)
    return manifest


def check_output_dir(output_dir: Path) -> None:
    """Raise ``FileExistsError`` if the requested output path already exists."""
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory. {output_dir} already exists.")


def process_esci(raw_dir: Path | None = None, output_dir: Path | None = None,
                 *, seed: int | None = None, config: EsciConfig | None = None) -> dict:
    """Process the separate Amazon examples and products into query slates.

    Look for both Parquet files directly under ``raw_dir`` or in the configured
    subdirectory. Read query judgments, allocate the splits, then join metadata
    for the candidates being exported. Return the manifest after publishing to
    a new ``output_dir``. Omitted paths and seed come from ``config`` or the
    default JSON file.

    Example: ``process_esci(Path("raw_esci"), Path("processed_esci"), seed=42)``.
    """
    config = config or load_esci_config()
    configure_logging(config.log_level)
    raw_dir = config.raw_dir if raw_dir is None else Path(raw_dir)
    output_dir = config.output_dir if output_dir is None else Path(output_dir)
    seed = config.seed if seed is None else seed
    check_output_dir(output_dir)
    for folder in (raw_dir, raw_dir / config.raw_subdirectory):
        if (folder / config.examples_file).is_file() and (folder / config.products_file).is_file():
            break
    else:
        raise FileNotFoundError(f"Expected {config.examples_file} and {config.products_file} under {raw_dir}")

    LOGGER.info("Processing %s release %s from %s (seed %s)", config.raw_dataset_id, config.release, folder, seed)
    with pq.ParquetFile(folder / config.examples_file) as examples:
        query_id_type = examples.schema_arrow.field("query_id").type
        batches = examples.iter_batches(columns=[*EXAMPLE_COLUMNS, "split", config.release_flag],
                                        batch_size=config.read_batch_size)
        splits, excluded = split_slates(
            read_slates(batches, config, total_rows=examples.metadata.num_rows), config, seed,
        )
    with pq.ParquetFile(folder / config.products_file) as products:
        catalog = load_product_text(products, splits, config)
    return publish_splits(output_dir, splits, excluded, query_id_type, config,
                          source=config.raw_dataset_id, seed=seed, catalog=catalog)


def iter_hf_batches(dataset: DatasetDict, config: EsciConfig) -> Iterable[pa.Table]:
    """Yield the train and test tables as projected, split-tagged Arrow batches.

    The joined Hugging Face rows already include individual product fields.
    Read the configured fields in batches and add the source split name as a
    column so both source formats can use the same slate reader.
    """
    columns = [*EXAMPLE_COLUMNS, config.release_flag, *config.product_fields]
    for split in ("train", "test"):
        table = dataset[split].select_columns(columns).with_format("arrow")
        LOGGER.info("Reading %s source %s split (%s rows)", config.hf_dataset_id, split, f"{table.num_rows:,}")
        for batch in table.iter(batch_size=config.read_batch_size):
            yield batch.append_column("split", pa.repeat(split, batch.num_rows))


def process_hf_esci(dataset: DatasetDict, output_dir: Path | None = None,
                    *, seed: int | None = None, config: EsciConfig | None = None) -> dict:
    """Process an already loaded ``tasksource/esci`` DatasetDict.

    Pass the full DatasetDict with its source ``train`` and ``test`` splits.
    Read product metadata from each judgment and use the same allocation and
    export rules as the separate Parquet input. Omitted settings come from the
    default JSON file or the provided ``config``. Return the published manifest.

    Example: ``process_hf_esci(esci, output_dir=Path("processed_esci"))``, where
    ``esci`` is the DatasetDict already loaded in the notebook.
    """
    config = config or load_esci_config()
    configure_logging(config.log_level)
    output_dir = config.output_dir if output_dir is None else Path(output_dir)
    seed = config.seed if seed is None else seed
    check_output_dir(output_dir)
    if not {"train", "test"}.issubset(dataset):
        raise ValueError(f"Pass the full {config.hf_dataset_id} DatasetDict with train and test splits.")
    query_id_type = dataset["train"].features.arrow_schema.field("query_id").type
    total_rows = dataset["train"].num_rows + dataset["test"].num_rows
    LOGGER.info("Processing %s release %s (seed %s)", config.hf_dataset_id, config.release, seed)
    batches = iter_hf_batches(dataset, config)
    splits, excluded = split_slates(
        read_slates(batches, config, inline_products=True, total_rows=total_rows), config, seed,
    )
    return publish_splits(output_dir, splits, excluded, query_id_type, config,
                          source=config.hf_dataset_id, seed=seed)


def main() -> None:
    """Run preprocessing from the CLI and print the completed dataset manifest.

    Load the selected JSON settings file and apply explicit CLI overrides.
    For the Hugging Face source, reuse a saved DatasetDict if present or load
    the configured dataset ID using the raw directory as the datasets cache.

    Example: ``python -m data.process_esci --source tasksource --config configs/esci.json``.
    """
    parser = argparse.ArgumentParser(usage="python -m data.process_esci [options]", description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH,
                        help="JSON settings file (default: configs/esci.json)")
    parser.add_argument("--source", choices=("raw", "tasksource"),
                        help="Override the configured source")
    parser.add_argument("--raw-dir", type=Path,
                        help="Raw files, a saved DatasetDict, or a Hugging Face datasets cache directory")
    parser.add_argument("--output-dir", type=Path, help="New directory for the output splits")
    parser.add_argument("--seed", type=int, help="Override the configured query assignment seed")
    parser.add_argument("--log-level", type=str.upper, choices=LOG_LEVELS,
                        help="Override the configured console log level")
    args = parser.parse_args()

    config = load_esci_config(args.config)
    if args.log_level is not None:
        config = replace(config, log_level=args.log_level)
    configure_logging(config.log_level)
    source = args.source or config.default_source
    raw_dir = args.raw_dir if args.raw_dir is not None else config.raw_dir
    output_dir = args.output_dir if args.output_dir is not None else config.output_dir
    if source == "tasksource":
        from datasets import load_dataset, load_from_disk

        check_output_dir(output_dir)
        # Reuse a DatasetDict saved in Drive, or use the given directory as the
        # datasets cache when loading the configured Hub release.
        if (raw_dir / "dataset_dict.json").is_file():
            LOGGER.info("Loading saved %s dataset from %s", config.hf_dataset_id, raw_dir)
            dataset = load_from_disk(str(raw_dir))
        else:
            LOGGER.info("Loading %s with datasets cache at %s", config.hf_dataset_id, raw_dir)
            dataset = load_dataset(config.hf_dataset_id, cache_dir=str(raw_dir))
        manifest = process_hf_esci(dataset, output_dir, seed=args.seed, config=config)
    else:
        manifest = process_esci(raw_dir, output_dir, seed=args.seed, config=config)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
