"""Data loading and preprocessing entry point.

This script loads, preprocesses, and optionally saves single-cell perturbation data.
Supports various data sources and transformation pipelines.

Usage:
    python -m d2r2.modelcore.load_data data=<data_config> [other_options]
    
    Example:
        python -m d2r2.modelcore.load_data data=vcc_data output_path=./processed_data
        python -m d2r2.modelcore.load_data data=vcc_data seed=42 save=true
"""

import logging
from typing import Optional
import hydra
import lightning as L
from omegaconf import DictConfig
from hydra.core.hydra_config import HydraConfig



log = logging.getLogger(__name__)


def load_data(runtime_context: dict) -> dict:
    """Load and preprocess single-cell perturbation data.
    
    Args:
        runtime_context: Dictionary containing 'cfg' and other runtime information
        
    Returns:
        Dictionary with loaded dataset information and statistics
    """
    cfg = runtime_context["cfg"]

    # Set seed for reproducibility
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    log.info("=" * 60)
    log.info("Loading Data Module")
    log.info("=" * 60)


    
    # Instantiate datamodule
    log.info("Instantiating datamodule <%s>", cfg.data._target_)
    datamodule: L.LightningDataModule = hydra.utils.instantiate(
        cfg.data,
        seed=cfg.seed,
    )

    # Setup datamodule (prepare data, create splits)
    log.info("Setting up datamodule...")
    datamodule.setup(stage="fit")

    # Gather statistics
    stats = {
        "task_name": cfg.get("task_name", "load_data"),
        "data_config": cfg.data._target_,
    }

    # Log and store dataset information
    if hasattr(datamodule, "train_dataset") and datamodule.train_dataset is not None:
        stats["num_train_cells"] = len(datamodule.train_dataset)
        log.info(f"✓ Train dataset: {stats['num_train_cells']} cells")
        
        if hasattr(datamodule, "num_genes"):
            stats["num_genes"] = datamodule.num_genes
            log.info(f"✓ Number of genes: {stats['num_genes']}")

    if hasattr(datamodule, "val_dataset") and datamodule.val_dataset is not None:
        stats["num_val_cells"] = len(datamodule.val_dataset)
        log.info(f"✓ Validation dataset: {stats['num_val_cells']} cells")

    if hasattr(datamodule, "test_dataset") and datamodule.test_dataset is not None:
        stats["num_test_cells"] = len(datamodule.test_dataset)
        log.info(f"✓ Test dataset: {stats['num_test_cells']} cells")

    # Get perturbation and covariate information
    if hasattr(datamodule, "train_context"):
        context = datamodule.train_context
        if "perturbation_uniques" in context:
            stats["num_perturbations"] = len(context["perturbation_uniques"])
            log.info(f"✓ Number of unique perturbations: {stats['num_perturbations']}")
            log.info(f"  Perturbations: {context['perturbation_uniques'][:5]}{'...' if len(context['perturbation_uniques']) > 5 else ''}")

        if "covariate_uniques" in context:
            stats["num_covariates"] = len(context["covariate_uniques"])
            log.info(f"✓ Number of covariate groups: {stats['num_covariates']}")
            for cov_key, cov_values in context["covariate_uniques"].items():
                log.info(f"  {cov_key}: {cov_values}")

    if hasattr(datamodule, "embedding_width") and datamodule.embedding_width is not None:
        stats["embedding_width"] = datamodule.embedding_width
        log.info(f"✓ Embedding dimension: {stats['embedding_width']}")

    # Log transform pipeline and sample data
    if hasattr(datamodule, "train_dataset") and datamodule.train_dataset is not None:
        log.info("=" * 60)
        log.info("Transform Pipeline Analysis")
        log.info("=" * 60)
        
        train_dataset = datamodule.train_dataset
        test_dataset = datamodule.test_dataset
        
        # Get a sample before transform
        if hasattr(train_dataset, "_transform"):
            transform = train_dataset._transform
            if transform is not None:
                log.info(f"Transform pipeline: {transform}")
        
        # Get first sample to inspect
        try:
            sample = train_dataset[0]
            test_sample = test_dataset[0]
            
            log.info("Sample Data (after transform):")
            log.info(f"  Cell ID: {sample.id}")
            log.info(f"  Perturbations: {sample.perturbations}")
            if sample.covariates:
                log.info(f"  Covariates: {sample.covariates}")
            
            # Gene expression info
            if hasattr(sample.gene_expression, 'shape'):
                expr = sample.gene_expression
                log.info(f"  Gene expression shape: {expr.shape}")
                log.info(f"  Gene expression dtype: {expr.dtype}")
                
                # Show statistics
                if hasattr(expr, 'numpy'):  # torch tensor
                    import torch
                    expr_np = expr.numpy() if isinstance(expr, torch.Tensor) else expr
                else:
                    expr_np = expr
                
                import numpy as np
                if len(expr_np.shape) == 1:
                    expr_flat = expr_np
                else:
                    expr_flat = expr_np.flatten()
                
                log.info(f"  Min value: {expr_flat.min():.4f}")
                log.info(f"  Max value: {expr_flat.max():.4f}")
                log.info(f"  Mean value: {expr_flat.mean():.4f}")
                log.info(f"  Unique values: {len(np.unique(expr_flat))}")
                
                # Show first few values
                if len(expr_np.shape) == 1:
                    log.info(f"  First 10 values: {expr_np[:10]}")
                else:
                    log.info(f"  First 10 values (flattened): {expr_flat[:10]}")
            
            # If original values are preserved (binning with keep_original)
            if hasattr(sample, 'gene_expression_original') and sample.gene_expression_original is not None:
                orig = sample.gene_expression_original
                log.info(f"Original gene expression (preserved):")
                log.info(f"    Shape: {orig.shape}")
                log.info(f"    Dtype: {orig.dtype}")
                log.info(f"    Min: {orig.min():.4f}, Max: {orig.max():.4f}")

                log.info(f"bin_edges: {getattr(sample, 'bin_edges', 'N/A')}")
        except Exception as e:
            log.warning(f"Could not sample data: {e}")

    # Optional: Save processed data
    if cfg.get("save", False):
        log.info("=" * 60)
        log.info("Saving Processed Data")
        log.info("=" * 60)
        
        output_path = cfg.get("output_path", "./processed_data")
        log.info(f"Output path: {output_path}")
        
        # Save train dataset
        if hasattr(datamodule, "train_dataset") and datamodule.train_dataset is not None:
            train_adata = datamodule.train_dataset.to_anndata(datamodule.train_context)
            train_file = f"{output_path}/train_data.h5ad"
            log.info(f"Saving train data to {train_file}...")
            train_adata.write_h5ad(train_file)
            log.info(f"✓ Saved {train_adata.n_obs} cells, {train_adata.n_vars} genes")

        # Save validation dataset
        if hasattr(datamodule, "val_dataset") and datamodule.val_dataset is not None:
            val_adata = datamodule.val_dataset.to_anndata(datamodule.train_context)
            val_file = f"{output_path}/val_data.h5ad"
            log.info(f"Saving validation data to {val_file}...")
            val_adata.write_h5ad(val_file)
            log.info(f"✓ Saved {val_adata.n_obs} cells, {val_adata.n_vars} genes")

        # Save test dataset
        if hasattr(datamodule, "test_dataset") and datamodule.test_dataset is not None:
            test_adata = datamodule.test_dataset.to_anndata(datamodule.train_context)
            test_file = f"{output_path}/test_data.h5ad"
            log.info(f"Saving test data to {test_file}...")
            test_adata.write_h5ad(test_file)
            log.info(f"✓ Saved {test_adata.n_obs} cells, {test_adata.n_vars} genes")

        stats["saved"] = True
        stats["output_path"] = output_path

    log.info("=" * 60)
    log.info("Data Loading Complete!")
    log.info("=" * 60)

    return stats


@hydra.main(
    version_base="1.3",
    config_path="../configs",
    config_name="load_data.yaml"
)
def main(cfg: DictConfig) -> None:
    """Main entry point for data loading.
    
    Args:
        cfg: Hydra configuration object
    """
    runtime_context = {
        "cfg": cfg,
        "trial_number": HydraConfig.get().job.get("num")
    }

    # Load and preprocess data
    stats = load_data(runtime_context)

    # Log final summary
    log.info("Data Loading Summary:")
    for key, value in stats.items():
        if key not in ["perturbation_uniques", "covariate_uniques"]:
            log.info(f"  {key}: {value}")


if __name__ == "__main__":

    main()
