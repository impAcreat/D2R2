
import gc
import os
from pathlib import Path

import anndata as ad
import scanpy as sc

print("anndata version:", ad.__version__)
print("scanpy version:", sc.__version__)

dir_path = Path.cwd() / "data"
h5ad_paths = sorted(dir_path.glob("srivatsan20_highest_dose_processed_selfid.h5ad"))

print("Number of candidate h5ad files:", len(h5ad_paths))
for p in h5ad_paths:
    print(" -", p)

N_TOP_GENES = 1000
HVG_LAYER = "counts"
HVG_FLAVOR = "seurat"

print({
    "n_top_genes": N_TOP_GENES,
    "layer": HVG_LAYER,
    "flavor": HVG_FLAVOR,
})

def subset_to_hvg_and_overwrite(
    h5ad_path: str | Path,
    n_top_genes: int = N_TOP_GENES,
    layer: str = HVG_LAYER,
    flavor: str = HVG_FLAVOR,
) -> None:
    path = Path(h5ad_path)
    print(f"\n=== Processing {path.name} ===")

    adata = ad.read_h5ad(path)
    print("Original shape:", adata.shape)

    # if layer not in adata.layers:
    #     raise KeyError(
    #         f"{path.name} does not contain layer={layer!r}; available layers: {list(adata.layers.keys())}"
    #     )

    sc.pp.highly_variable_genes(
        adata,
        # layer=layer,
        n_top_genes=n_top_genes,
        flavor=flavor,
        subset=False,
        inplace=True,
    )

    print("Shape after HVG annotation:", adata.shape)

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    adata.write_h5ad(tmp_path)
    os.replace(tmp_path, path)
    print("Overwritten:", path)

    del adata
    gc.collect()

for h5ad_path in h5ad_paths:
    subset_to_hvg_and_overwrite(h5ad_path)
