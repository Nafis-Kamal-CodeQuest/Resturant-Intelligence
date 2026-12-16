import importlib.metadata as m

pkgs = [
    "torch", "scikit-learn", "joblib", "numpy", "pytest",
    "cloudpickle", "threadpoolctl", "narwhals", "supervision",
]
for p in pkgs:
    try:
        meta = m.metadata(p)
        lic = meta.get("License") or meta.get("License-Expression") or "(blank)"
        cls = [c for c in (meta.get_all("Classifier") or []) if "License" in c]
        print(f"{p}: License={lic!r}  classifiers={cls}")
    except Exception as e:
        print(f"{p}: ERROR {e}")
