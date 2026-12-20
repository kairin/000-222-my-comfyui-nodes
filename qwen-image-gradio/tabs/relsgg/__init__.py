"""RelateAnything: open-vocabulary relation prediction from boxes or masks (inference only).

    from tabs.relsgg import RelateAnything
    ra = RelateAnything.from_checkpoint("<folder>/model.pth")   # text_student.pt, calibration.json beside it
    triplets = ra.predict(image, boxes_xyxy)

Vendored from the RelateAnything code (Apache-2.0, see LICENSE and SOURCE.md): the inference path only, no training,
data or export code. The package loads its model lazily.
"""
from .config import RelSGGConfig
from .vocabulary import DEFAULT_PREDICATES, TRAIN_TEMPLATES

__all__ = ["RelateAnything", "RelSGG", "RelSGGConfig", "DEFAULT_PREDICATES", "TRAIN_TEMPLATES"]


def __getattr__(name):
    if name == "RelateAnything":
        from .api import RelateAnything
        return RelateAnything
    if name == "RelSGG":
        from .model import RelSGG
        return RelSGG
    raise AttributeError(f"module 'relsgg' has no attribute {name!r}")
