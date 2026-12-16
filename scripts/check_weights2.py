import pathlib as pl, sys

# rfdetr package licence files — no model import
site = pl.Path(sys.prefix) / "Lib" / "site-packages"
rfdetr_dir = site / "rfdetr"
lics = list(rfdetr_dir.rglob("LICENSE*")) + list(rfdetr_dir.rglob("NOTICE*"))
print("rfdetr licence files:", lics)

# MobileNetV3 weight meta — inspect the Weights enum without loading the model
import torchvision.models.mobilenetv3 as _m
w = _m.MobileNet_V3_Small_Weights.IMAGENET1K_V1
print("url:", w.url)
meta = w.meta
print("meta keys:", list(meta.keys()))
print("license:", meta.get("license", "(no license key)"))
print("recipe:", meta.get("recipe", "(none)"))
