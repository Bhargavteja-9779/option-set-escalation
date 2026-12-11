"""Download the four public datasets and the backbone LM (all from PyPI / GitHub).

CLINC150 : https://github.com/clinc/oos-eval (data_full.json)                       CC BY 3.0
BANKING77: https://github.com/PolyAI-LDN/task-specific-datasets (banking_data)       CC BY 4.0
HWU64    : https://github.com/xliuhw/NLU-Evaluation-Data (AnnotatedData, all)        CC BY 4.0
MetaTool : https://github.com/HowieHwong/MetaTool (ToolE all_clean_data + plugin_des) MIT
Backbone : PyPI package llm-smollm2==0.1.2 bundles SmolLM2-135M-Instruct.Q4_1.gguf  Apache-2.0
Secondary: spaCy en_core_web_md 3.7.1 (GitHub release)                              MIT
"""
import hashlib
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MC = ROOT / "models_cache"
FILES = {
    "clinc150_data_full.json": "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json",
    "banking77_train.csv": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv",
    "banking77_test.csv": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv",
    "hwu64_raw.csv": "https://raw.githubusercontent.com/xliuhw/NLU-Evaluation-Data/master/AnnotatedData/NLU-Data-Home-Domain-Annotated-All.csv",
    "metatool_all_clean_data.csv": "https://raw.githubusercontent.com/HowieHwong/MetaTool/master/dataset/data/all_clean_data.csv",
    "metatool_plugin_des.json": "https://raw.githubusercontent.com/HowieHwong/MetaTool/master/dataset/plugin_des.json",
}
# sha256 of the files used in the paper (downloaded 29 Sept 2026); a mismatch means the upstream file changed
DATA_SHA256 = {
    "metatool_all_clean_data.csv": "cf2eb0474396677530931def51012da4e88f9f34f655332f04177b2054101baf",
    "metatool_plugin_des.json": "c446ade5acfb8e16c477124250665021e63b11bf6cb232db04fc9ba6bed0389a",
}
GGUF_SHA256 = "b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    MC.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        p = RAW / name
        if not p.exists():
            print("downloading", url)
            urllib.request.urlretrieve(url, p)
        if name in DATA_SHA256 and hashlib.sha256(p.read_bytes()).hexdigest() != DATA_SHA256[name]:
            print(f"WARNING: {name} differs from the version used in the paper")
    g = MC / "SmolLM2-135M-Instruct.Q4_1.gguf"
    if not g.exists():
        with tempfile.TemporaryDirectory() as td:
            subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "llm-smollm2==0.1.2", "-d", td], check=True)
            whl = next(Path(td).glob("llm_smollm2-*.whl"))
            with zipfile.ZipFile(whl) as z:
                g.write_bytes(z.read("llm_smollm2/SmolLM2-135M-Instruct.Q4_1.gguf"))
    h = hashlib.sha256(g.read_bytes()).hexdigest()
    assert h == GGUF_SHA256, f"unexpected GGUF checksum {h}"
    print("data and backbone ready; GGUF sha256 verified")


if __name__ == "__main__":
    main()
