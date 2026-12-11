"""Pre-compute and cache frozen backbone features for all splits and all option texts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.datasets import LOADERS, load_dataset  # noqa: E402
from src.models.backbone import featurize  # noqa: E402
from src.preprocessing.text import humanize_label  # noqa: E402
from src.utils import get_logger  # noqa: E402

if __name__ == "__main__":
    backbones = sys.argv[1:2] or ["smollm2"]
    log = get_logger("featurize")
    for bb in backbones:
        for name in (sys.argv[2:] if len(sys.argv) > 2 else LOADERS):
            ds = load_dataset(name)
            featurize(ds.get("option_text") or [humanize_label(l) for l in ds["labels"]], bb)
            for s, d in ds["splits"].items():
                f = featurize(d["text"], bb)
                log.info(f"{bb} {name} {s} {f.shape}")
