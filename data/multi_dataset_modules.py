"""Multi-Dataset Lightning Data Module for combining multiple datasets."""
import warnings
from typing import Any, Sequence
import gc

from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate
import lightning as L
from torch.utils.data import DataLoader, ConcatDataset
import numpy as np
import torch
import bisect

from scipy.sparse import vstack
from .types import Example, Batch, SparseVector
from .modules import AnnDataLitModule
from .utils import batch_dataloader

class CellConcatDataset(ConcatDataset):
    def collate_csr_or_str(self, batch: Sequence[list[str]] | Sequence[torch.Tensor] | Sequence[SparseVector]):
        if isinstance(batch[0], list):
            # List of lists of strings
            return [item for sublist in batch for item in sublist]
        elif isinstance(batch[0], torch.Tensor):
            return torch.cat(batch, dim=0)
        else:
            # List of sparse vectors
            return vstack([item for item in batch])
        
    def get_sub_item(self, idx: int|list):
        if idx < 0:
            if -idx > len(self):
                raise ValueError(
                    "absolute value of index should not exceed dataset length"
                )
            idx = len(self) + idx
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        return self.datasets[dataset_idx][sample_idx]
        
    def __getitem__(self, idx):
        if isinstance(idx, int):
            return self.get_sub_item(idx)
        else:
            # dataset_indices = [bisect.bisect_right(self.cumulative_sizes, i) for i in idx]
            # sample_indices = [i - (self.cumulative_sizes[d_idx - 1] if d_idx > 0 else 0) for i, d_idx in zip(idx, dataset_indices)]
            samples: list[Example] = [self.get_sub_item(i) for i in idx]
            # Combine samples into a single batch
            batch = Batch(
                gene_expression=self.collate_csr_or_str([s.gene_expression for s in samples]),
                perturbations=torch.tensor([[0]]), #self.collate_csr_or_str([s.perturbations for s in samples]),
                covariates=None, #{key: self.collate_csr_or_str([s.covariates[key] for s in samples]) for key in samples[0].covariates.keys()},
                controls=None, # self.collate_csr_or_str([s.controls for s in samples]) if samples[0].controls is not None else None,
                id=None, #[s.id for s in samples] if samples[0].id is not None else None,
                gene_names=None, #self.collate_csr_or_str([s.gene_names for s in samples]) if samples[0].gene_names is not None else None,
                embeddings=None, #None if samples[0].embeddings is None else np.vstack([s.embeddings for s in samples]),
                gene_expression_original=None, #self.collate_csr_or_str([s.gene_expression_original for s in samples]) if samples[0].gene_expression_original is not None else None,
                bin_edges=None, #samples[0].bin_edges,
                gene_ids=self.collate_csr_or_str([s.gene_ids for s in samples]) if samples[0].gene_ids is not None else None,
            )
            
            return batch

class MultiDatasetLitModule(L.LightningDataModule):
    """Lightning Data Module that combines multiple AnnDataLitModule instances.
    
    This class allows loading multiple datasets with different configurations,
    where each dataset can have its own processing pipeline, but all produce
    the same output format. The datasets are concatenated into single dataloaders
    for training, validation, and testing.
    """

    def __init__(
        self,
        datasets: DictConfig | dict | list,
        batch_size: int | None = None,
        num_workers: int | None = None,
        num_val_workers: int | None = None,
        num_test_workers: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__()

        if isinstance(datasets, (dict, DictConfig)):
            datasets = list(datasets.values())

        if not datasets or len(datasets) == 0:
            raise ValueError("At least one dataset configuration must be provided")
        
        # Store configuration
        self.dataset_configs = datasets
        self.override_batch_size = batch_size
        self.override_num_workers = num_workers
        self.override_num_val_workers = num_val_workers
        self.override_num_test_workers = num_test_workers
        
        # Initialize individual data modules
        self.data_modules: list[AnnDataLitModule] = []
        
        print(f"Initializing MultiDatasetLitModule with {len(datasets)} datasets...")
        
        for idx, data_module in enumerate(datasets):
            print(f"  Loading dataset {idx + 1}/{len(datasets)}...")
            self.data_modules.append(data_module)
        
        # Verify compatibility across datasets
        self._verify_dataset_compatibility()
        
        # Use the first data module's properties as defaults
        # self.batch_size = self.data_modules[0].batch_size
        # self.num_workers = self.data_modules[0].num_workers
        # self.batch_sample = self.data_modules[0].batch_sample
        self.batch_size = self.override_batch_size if self.override_batch_size is not None else self.data_modules[0].batch_size
        self.num_workers = self.override_num_workers if self.override_num_workers is not None else self.data_modules[0].num_workers
        self.batch_sample = self.data_modules[0].batch_sample
        
        # Build combined datasets
        self.train_dataset = self._build_train_dataset()
        self.val_dataset = self._build_val_dataset()
        self.test_dataset = self._build_test_dataset()

        # To Adapt
        self.train_context = None
        self.evaluation = None

        
        print(f"Successfully initialized {len(self.data_modules)} datasets")
    
    def _verify_dataset_compatibility(self):
        """Verify that all datasets are compatible (same gene set, batch_sample mode, etc.)."""
        if len(self.data_modules) <= 1:
            return
        
        reference_module = self.data_modules[0]
        ref_num_genes = reference_module.num_genes
        ref_batch_sample = reference_module.batch_sample
        
        for idx, module in enumerate(self.data_modules[1:], start=1):
            # Check gene count
            if module.num_genes != ref_num_genes:
                warnings.warn(
                    f"Dataset {idx} has {module.num_genes} genes, "
                    f"but dataset 0 has {ref_num_genes} genes. "
                    f"This may cause issues during training."
                )
            
            # Check batch_sample mode
            if module.batch_sample != ref_batch_sample:
                raise ValueError(
                    f"Dataset {idx} has batch_sample={module.batch_sample}, "
                    f"but dataset 0 has batch_sample={ref_batch_sample}. "
                    f"All datasets must use the same batch_sample mode."
                )
            
            # Check batch size consistency
            if module.batch_size != reference_module.batch_size:
                warnings.warn(
                    f"Dataset {idx} has batch_size={module.batch_size}, "
                    f"but dataset 0 has batch_size={reference_module.batch_size}. "
                    f"Using dataset 0's batch_size for combined dataloaders."
                )
    
    def _build_train_dataset(self) -> CellConcatDataset | None:
        """Build combined training dataset from all data modules."""
        train_datasets = []
        
        for module in self.data_modules:
            if hasattr(module, 'train_dataset') and module.train_dataset is not None:
                train_datasets.append(module.train_dataset)
        
        if not train_datasets:
            return None
        
        return CellConcatDataset(train_datasets)
    
    def _build_val_dataset(self) -> CellConcatDataset | None:
        """Build combined validation dataset from all data modules."""
        val_datasets = []
        
        for module in self.data_modules:
            if hasattr(module, 'val_dataset') and module.val_dataset is not None:
                val_datasets.append(module.val_dataset)
        
        if not val_datasets:
            return None
        
        return CellConcatDataset(val_datasets)
    
    def _build_test_dataset(self) -> CellConcatDataset | None:
        """Build combined test dataset from all data modules."""
        test_datasets = []
        
        for module in self.data_modules:
            if hasattr(module, 'test_dataset') and module.test_dataset is not None:
                test_datasets.append(module.test_dataset)
        
        if not test_datasets:
            return None
        
        return CellConcatDataset(test_datasets)
    
    @property
    def num_genes(self) -> int:
        """Number of genes in the dataset (from first dataset)."""
        return self.data_modules[0].num_genes
    
    @property
    def embedding_width(self) -> int | None:
        """Width of the embeddings (from first dataset)."""
        return self.data_modules[0].embedding_width
    
    @property
    def num_perturbations(self) -> int:
        """Total number of unique perturbations across all datasets."""
        all_perturbations = set()
        for module in self.data_modules:
            all_perturbations.update(module.train_context.get("perturbation_uniques", []))
        return len(all_perturbations)
    
    def train_dataloader(self) -> DataLoader:
        """Combine train datasets from all data modules."""
        if self.train_dataset is None:
            raise RuntimeError("No training datasets available")
        
        # Use the same dataloader creation logic as individual modules
        if self.batch_sample:
            return batch_dataloader(
                self.train_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                collate_fn=self.data_modules[0].example_collate_fn,
            )
        else:
            return DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                collate_fn=self.data_modules[0].example_collate_fn,
                shuffle=True,
            )
    
    def val_dataloader(self) -> DataLoader | None:
        """Combine validation datasets from all data modules."""
        if self.val_dataset is None:
            return None
        
        num_val_workers = (
            self.data_modules[0].num_val_workers 
            if hasattr(self.data_modules[0], 'num_val_workers') 
            else self.num_workers
        )
        
        # Use the same dataloader creation logic as individual modules
        if self.batch_sample:
            return batch_dataloader(
                self.val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=num_val_workers,
                collate_fn=self.data_modules[0].example_collate_fn,
            )
        else:
            return DataLoader(
                self.val_dataset,
                batch_size=self.batch_size,
                num_workers=num_val_workers,
                collate_fn=self.data_modules[0].example_collate_fn,
                shuffle=False,
            )
    
    def test_dataloader(self) -> DataLoader | None:
        """Combine test datasets from all data modules."""
        if self.test_dataset is None:
            return None
        
        num_test_workers = (
            self.data_modules[0].num_test_workers 
            if hasattr(self.data_modules[0], 'num_test_workers') 
            else self.num_workers
        )
        
        # For test, use evaluation chunk_size if available
        test_batch_size = self.batch_size
        if hasattr(self.data_modules[0], 'evaluation') and self.data_modules[0].evaluation is not None:
            test_batch_size = self.data_modules[0].evaluation.chunk_size
        
        return batch_dataloader(
            self.test_dataset,
            batch_size=test_batch_size,
            shuffle=False,
            num_workers=num_test_workers,
            collate_fn=self.data_modules[0].example_collate_fn,
        )
    
    def teardown(self, stage: str | None = None):
        """Clean up resources."""
        for module in self.data_modules:
            if hasattr(module, 'teardown'):
                module.teardown(stage)
        gc.collect()
