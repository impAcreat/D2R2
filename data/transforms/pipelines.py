import numpy as np

from .base import Dispatch, Compose
from .encoders import OneHotEncode, MultiLabelEncode
from .ops import ToDense, ToFloat, ToInt, MapApply
from .filter import FilterGenes
from .binning import BinGeneExpression, GetBinEdge


class SingleCellPipeline(Dispatch):
    """Single cell transform pipeline."""

    def __init__(
        self,
        perturbation_uniques: set[str],
        covariate_uniques: dict[str:set],
    ) -> None:
        covariate_transform = {
            key: Compose([OneHotEncode(uniques), ToFloat()])
            for key, uniques in covariate_uniques.items()
        }
        super().__init__(
            perturbations=Compose(
                [
                    MultiLabelEncode(perturbation_uniques),
                    ToFloat(),
                ]
            ),
            gene_expression=ToDense(),
            covariates=MapApply(covariate_transform),
        )


class SingleCellPipeline_HvgAndBin(Dispatch):
    def __init__(
        self,
        perturbation_uniques: set[str],
        covariate_uniques: dict[str:set],
        hvg_indices,
        bin_load_path: str = None,
    ) -> None:
        if hvg_indices is None:
            raise ValueError("SingleCellPipeline_HvgAndBin requires precomputed hvg_indices")

        covariate_transform = {
            key: Compose([OneHotEncode(uniques), ToFloat()])
            for key, uniques in covariate_uniques.items()
        }
        gene_filter = FilterGenes(hvg_indices)
        bin_trans = BinGeneExpression(bin_load_path)
        get_bin_edges = GetBinEdge(bin_trans)
        super().__init__(
            perturbations=Compose(
                [
                    MultiLabelEncode(perturbation_uniques),
                    ToFloat(),
                ]
            ),
            gene_expression=Compose(
                [
                    gene_filter,
                    bin_trans,
                    ToInt(),
                ]
            ),
            covariates=MapApply(covariate_transform),
            gene_expression_original=ToDense(),
            bin_edges=get_bin_edges,
            gene_ids=gene_filter,
            gene_names=gene_filter,
        )


class SingleCellPipeline_Test(Dispatch):
    def __init__(
        self,
        perturbation_uniques: set[str],
        covariate_uniques: dict[str:set],
        hvg_indices,
        bin_load_path: str = None,
    ) -> None:
        if hvg_indices is None:
            raise ValueError("SingleCellPipeline_HvgAndBin requires precomputed hvg_indices")

        covariate_transform = {
            key: Compose([OneHotEncode(uniques), ToFloat()])
            for key, uniques in covariate_uniques.items()
        }
        gene_filter = FilterGenes(hvg_indices)
        bin_trans = BinGeneExpression(bin_load_path)
        get_bin_edges = GetBinEdge(bin_trans)
        super().__init__(
            perturbations=Compose(
                [
                    MultiLabelEncode(perturbation_uniques),
                    ToFloat(),
                ]
            ),
            gene_expression=ToDense(),
            covariates=MapApply(covariate_transform),
            bin_edges=get_bin_edges,
            gene_ids=gene_filter,
        )
