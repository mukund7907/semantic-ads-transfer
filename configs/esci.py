"""Read and validate the JSON settings shared by the ESCI CLI and notebooks."""

from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path


DEFAULT_CONFIG_PATH = Path(__file__).with_suffix(".json")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_PROGRESS_INTERVAL_SECONDS = 10


@dataclass(frozen=True)
class SplitRule:
    """Specify the labeled training quota and remainder pool for one locale.

    Each entry under ``splits.locales`` creates one rule. Set exactly one of
    ``train_percent`` for a percentage rounded down or ``train_queries`` for a
    fixed count. The unit is a query ID with its entire candidate slate. The
    eligible population comes from the source training split after removing
    queries that overlap test. The processor keeps the source test membership.

    ``remainder`` names the output pool for eligible queries left after the
    quota is filled. ``validation`` retains judgments, and ``pseudo_train``
    omits them so the teacher can produce its own labels.
    """

    remainder: str
    train_percent: int | None = None
    train_queries: int | None = None

    def __post_init__(self) -> None:
        """Validate the quota and remainder when the dataclass is constructed.

        Exactly one quota is required. A percentage is an integer from 0 to
        100 and a fixed quota is a nonnegative integer. Dataset-dependent
        checks, such as whether 500 eligible queries exist, happen during
        splitting once the processor has read the data.
        """
        if (self.train_percent is None) == (self.train_queries is None):
            raise ValueError("Set exactly one of train_percent and train_queries per locale.")
        if self.train_percent is not None and (
            type(self.train_percent) is not int or not 0 <= self.train_percent <= 100
        ):
            raise ValueError("train_percent must be an integer between 0 and 100.")
        if self.train_queries is not None and (type(self.train_queries) is not int or self.train_queries < 0):
            raise ValueError("train_queries must be a nonnegative integer.")
        if self.remainder not in {"validation", "pseudo_train"}:
            raise ValueError("remainder must be validation or pseudo_train.")

    def training_count(self, eligible_queries: int) -> int:
        """Return the requested training count for an eligible query population.

        The caller supplies the number of eligible query IDs in this locale.
        A fixed quota is returned as configured so the processor can report an
        error if there are too few eligible queries. Assignment of specific IDs
        and grouping of duplicate query texts happen in the processor.

        >>> SplitRule(remainder="validation", train_percent=70).training_count(11)
        7
        >>> SplitRule(remainder="pseudo_train", train_queries=500).training_count(1240)
        500
        """
        if self.train_percent is not None:
            return eligible_queries * self.train_percent // 100
        assert self.train_queries is not None  # Validated when constructing the rule.
        return self.train_queries


@dataclass(frozen=True)
class EsciConfig:
    """Hold the parsed settings consumed by both ESCI input paths.

    The settings cover input and output locations, release filtering, market
    rules, label mappings, gains, product text fields, batch I/O, and logging. The order
    of ``product_fields`` sets the order of fields in serialized text. Entry
    points can override configured paths and the seed for a single run.
    """

    raw_dir: Path
    output_dir: Path
    default_source: str
    raw_dataset_id: str
    hf_dataset_id: str
    raw_subdirectory: str
    examples_file: str
    products_file: str
    release: str
    release_flag: str
    seed: int
    split_rules: dict[str, SplitRule]
    label_codes: dict[str, str]
    gains: dict[str, float]
    product_fields: dict[str, str]
    read_batch_size: int
    write_batch_size: int
    product_text_cache_size: int
    compression: str
    log_level: str = DEFAULT_LOG_LEVEL
    progress_interval_seconds: float = DEFAULT_PROGRESS_INTERVAL_SECONDS


def load_esci_config(path: Path = DEFAULT_CONFIG_PATH) -> EsciConfig:
    """Load a UTF-8 JSON file and convert its sections to preprocessing settings.

    With no path, read the JSON file next to this module regardless of the
    current working directory. A custom path is resolved from the working
    directory. File and JSON parsing errors propagate to the caller. Invalid
    split quotas or other validated settings raise ``ValueError``.

    >>> isinstance(load_esci_config(), EsciConfig)
    True
    """
    with Path(path).open(encoding="utf-8") as file:
        config = json.load(file)

    paths, inputs = config["paths"], config["input"]
    release, splits, io = config["release"], config["splits"], config["io"]
    label_codes, gains = config["labels"]["codes"], config["labels"]["gains"]
    fields = config["products"]["fields"]
    if inputs["default_source"] not in {"raw", "tasksource"}:
        raise ValueError("default_source must be raw or tasksource.")
    if not splits["locales"]:
        raise ValueError("Configure at least one locale under splits.locales.")
    if type(splits["seed"]) is not int:
        raise ValueError("The split seed must be an integer.")
    if not gains or set(label_codes.values()) != set(gains):
        raise ValueError("Each configured label code must have a corresponding gain.")
    if not fields:
        raise ValueError("Configure at least one serialized product field.")
    for name, minimum in (("read_batch_size", 1), ("write_batch_size", 1), ("product_text_cache_size", 0)):
        if type(io[name]) is not int or io[name] < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}.")

    # Older run configs can omit logging and use the standard console settings.
    logging_settings = config.get("logging", {})
    log_level = logging_settings.get("level", DEFAULT_LOG_LEVEL)
    interval = logging_settings.get("progress_interval_seconds", DEFAULT_PROGRESS_INTERVAL_SECONDS)
    if log_level not in LOG_LEVELS:
        raise ValueError(f"logging.level must be one of {', '.join(LOG_LEVELS)}.")
    if type(interval) not in (int, float) or not isfinite(interval) or interval <= 0:
        raise ValueError("logging.progress_interval_seconds must be a positive number.")

    return EsciConfig(
        raw_dir=Path(paths["raw_dir"]), output_dir=Path(paths["output_dir"]),
        default_source=inputs["default_source"], raw_dataset_id=inputs["raw_dataset_id"],
        hf_dataset_id=inputs["hf_dataset_id"], raw_subdirectory=inputs["raw_subdirectory"],
        examples_file=inputs["examples_file"], products_file=inputs["products_file"],
        release=release["name"], release_flag=release["flag_column"], seed=splits["seed"],
        split_rules={locale: SplitRule(**rule) for locale, rule in splits["locales"].items()},
        label_codes=label_codes, gains=gains, product_fields=fields,
        log_level=log_level, progress_interval_seconds=interval, **io,
    )
