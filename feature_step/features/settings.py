"""Step settings: the values FeatureStep reads from its config, with today's defaults and checks."""
from dataclasses import dataclass  # frozen container of the settings
from typing import Optional  # type of the optional topic


@dataclass(frozen=True)  # read-only once built
class StepSettings:
    """Values read from the step config by read_settings."""

    feature_version: str  # FEATURE_VERSION, stripped
    min_detections_features: int  # minimum non-forced epochs per object
    use_xmatch: bool  # whether to ask the xmatch service
    xmatch_catalogs: list  # catalogs to cross-match against
    xmatch_config: dict  # arguments of the xmatch client
    schema: str  # db schema
    scribe_topic: Optional[str]  # topic of the scribe commands


def read_settings(config: dict) -> StepSettings:
    """Read and validate the step config; raise ValueError for a missing, non-string or blank FEATURE_VERSION."""
    scribe_topic = config["SCRIBE_PRODUCER_CONFIG"].get("TOPIC")  # topic of the scribe commands, read first as __init__ did
    use_xmatch = config.get("USE_XMATCH", False)  # off by default
    xmatch_catalogs = config.get("XMATCH_CATALOGS", ["allwise", "gaia"])  # catalogs from the config, with default
    schema = config.get("DB_CONFIG", {}).get("SCHEMA", "multisurvey")  # db schema, multisurvey by default; fails here on a None DB_CONFIG
    feature_version = config.get("FEATURE_VERSION")  # version from the step config
    if feature_version is None:  # key absent
        raise ValueError("FEATURE_VERSION is missing from the step config")  # no silent default
    if not isinstance(feature_version, str):  # float, int, bool or list: yaml read an unquoted value
        raise ValueError(f"FEATURE_VERSION must be a quoted string, got {feature_version!r}")  # 1.10 would become 1.1
    feature_version = feature_version.strip()  # text without surrounding blanks
    if not feature_version:  # empty or blank
        raise ValueError("FEATURE_VERSION is empty in the step config")  # no silent default
    xmatch_config = config.get("XMATCH_CONFIG", {})  # client arguments, empty by default
    min_detections = config.get("MIN_DETECTIONS_FEATURES", None)  # minimum non-forced epochs per object
    if min_detections is None:  # not configured
        min_detections = 1  # default: one detection
    else:  # configured
        min_detections = int(min_detections)  # may arrive as a string
    return StepSettings(  # every value read above
        feature_version=feature_version,  # validated version
        min_detections_features=min_detections,  # int, default 1
        use_xmatch=use_xmatch,  # as read
        xmatch_catalogs=xmatch_catalogs,  # as read
        xmatch_config=xmatch_config,  # as read
        schema=schema,  # as read
        scribe_topic=scribe_topic,  # as read
    )  # end of the settings
