# Download offline DICOM decoder wheels for the Kaggle notebooks (run once, internet on, same Kaggle image).
import subprocess, sys, platform, os, glob, hashlib, json
pkgs = ["pylibjpeg", "pylibjpeg-libjpeg", "pylibjpeg-openjpeg", "python-gdcm"]
os.makedirs("wheels", exist_ok=True)
print("python", platform.python_version(), platform.machine())
subprocess.run([sys.executable, "-m", "pip", "download", "--only-binary=:all:", "--no-deps",
                "-d", "wheels", *pkgs], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--find-links", "wheels", *pkgs], check=True)
import pydicom
from pydicom.pixels import get_decoder
from pydicom.uid import UID
ok = {u: get_decoder(UID(u)).is_available for u in
      ["1.2.840.10008.1.2.4.57", "1.2.840.10008.1.2.4.70", "1.2.840.10008.1.2.4.90", "1.2.840.10008.1.2.4.91"]}
files = {os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in sorted(glob.glob("wheels/*.whl"))}
json.dump({"python": platform.python_version(), "pydicom": pydicom.__version__, "decodable_after_install": ok,
           "wheels_sha256": files}, open("wheels_manifest.json", "w"), indent=1)
print(json.dumps(json.load(open("wheels_manifest.json")), indent=1))
assert all(ok.values()), ok
