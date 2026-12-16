import pathlib as pl
import rfdetr

pkg_dir = pl.Path(rfdetr.__file__).parent
lics = list(pkg_dir.rglob("LICENSE*")) + list(pkg_dir.rglob("NOTICE*"))
print("rfdetr package licence files:", lics)

import torchvision.models as tvm
w = tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1
print("mobilenet weights url:", w.url)
meta = getattr(w, "meta", {})
print("mobilenet weights meta keys:", list(meta.keys()) if isinstance(meta, dict) else meta)
lic_val = meta.get("license", "(no license key)") if isinstance(meta, dict) else "(not a dict)"
print("mobilenet weights license field:", lic_val)
