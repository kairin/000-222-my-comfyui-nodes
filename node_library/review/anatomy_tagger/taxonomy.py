"""Fixed v1 taxonomy; deliberately has no fine-anatomy classes."""

from dataclasses import dataclass

VERSION = "anatomy-v1"


@dataclass(frozen=True)
class TaxonomyClass:
    class_id: str
    source_label: str
    caption_token: str
    definition: str


CLASSES = (
    TaxonomyClass(
        "exposed_male_genital_region",
        "MALE_GENITALIA_EXPOSED",
        "exposed_male_genital_region",
        "Broad exposed male genital region; never infer a fine anatomy class.",
    ),
    TaxonomyClass(
        "exposed_female_genital_region",
        "FEMALE_GENITALIA_EXPOSED",
        "exposed_female_genital_region",
        "Broad exposed female genital region.",
    ),
    TaxonomyClass(
        "exposed_abdomen",
        "BELLY_EXPOSED",
        "exposed_abdomen",
        "Assessable visible abdomen skin; unassessable cases remain uncertain.",
    ),
)
BY_SOURCE = {item.source_label: item for item in CLASSES}
BY_ID = {item.class_id: item for item in CLASSES}


def normalize(source_label: str) -> str:
    return BY_SOURCE[source_label].class_id
