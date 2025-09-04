# trainer.py

import os
import gc
import time
from pathlib import Path
import torch
import torch.nn as nn
from ultralytics import YOLO


class YOLOTrainer:
    def __init__(
        self,
        data="data.yaml",
        model_size="n",
        epochs=100,
        imgsz=640,
        patience=30,
        device="auto",
        project="runs",
        name="yolo-optimized",
        lr0=0.01,
        lrf=0.01,
        dropout=0.0,
        warmup_epochs=0,
        batch_size=None,
        amp=True,
        use_scheduler=True,
        freeze_strategy="auto",
        save_period=10,
        cos_lr=True,
        profile=False,
        cache=False,
    ):
        """
        Advanced YOLOv8 Trainer with hyperparameter tuning, freeze strategies,
        dropout injection, and optimization tweaks.
        """

        self.data = data
        self.model_size = model_size
        self.epochs = epochs
        self.imgsz = imgsz
        self.patience = patience
        self.device = device
        self.project = project
        self.name = name
        self.lr0 = lr0
        self.lrf = lrf
        self.dropout = dropout
        self.warmup_epochs = warmup_epochs
        self.batch_size = batch_size
        self.amp = amp
        self.use_scheduler = use_scheduler
        self.freeze_strategy = freeze_strategy
        self.save_period = save_period
        self.cos_lr = cos_lr
        self.profile = profile
        self.cache = cache

        # Setup environment
        self._setup_environment()

        # Init model
        self.model = self._load_model()

        # Apply dropout if requested
        if self.dropout > 0:
            print(f"Adding dropout layers (p={self.dropout})")
            for m in self.model.model.modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    m.dropout = nn.Dropout(p=self.dropout)

    def _setup_environment(self):
        """Prepare device, batch size, and performance optimizations."""
        # Memory cleanup
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Performance flags
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            torch.set_float32_matmul_precision("high")

        # Device
        if self.device == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

        # Batch size calculation
        if self.batch_size is None:
            if self.model_size in ["n", "s"]:
                self.batch_size = 32
            elif self.model_size in ["m"]:
                self.batch_size = 16
            else:  # l, x
                self.batch_size = 8

            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
                if vram_gb > 16:
                    self.batch_size = int(self.batch_size * 1.5)
                elif vram_gb < 8:
                    self.batch_size = max(4, int(self.batch_size * 0.5))

    def _load_model(self):
        """Load YOLO model with pretrained weights."""
        start_time = time.time()
        print(f"Loading YOLOv8-{self.model_size} model...")
        model = YOLO(f"yolo11{self.model_size}.pt")
        print(f"Model loaded in {time.time() - start_time:.2f}s")
        return model

    def _get_train_args(self):
        """Return dictionary of training arguments."""
        # Workers
        num_workers = min(8, max(1, os.cpu_count() - 2))
        if self.batch_size <= 8:
            num_workers = max(1, num_workers // 2)

        # Augment strength scaling
        augment_strength = 1.0
        if self.epochs < 50:
            augment_strength = 0.7
        elif self.epochs > 200:
            augment_strength = 1.2

        # Training args
        return {
            "data": self.data,
            "epochs": self.epochs,
            "imgsz": self.imgsz,
            "patience": self.patience,
            "device": self.device,
            "seed": 42,
            "batch": self.batch_size,
            "workers": num_workers,
            "amp": self.amp,

            # Augmentation
            "augment": True,
            "mosaic": 0.5 * augment_strength,
            "mixup": 0.1 * augment_strength,
            "copy_paste": 0,
            "fliplr": 0.5 * augment_strength,
            "degrees": 5.0 * augment_strength,
            "perspective": 0.0007 * augment_strength,

            # Learning rate & scheduler
            "lr0": self.lr0,
            "lrf": self.lrf,
            "warmup_epochs": self.warmup_epochs,
            "warmup_momentum": 0.8,
            "cos_lr": self.cos_lr,

            # Data handling
            "rect": True,
            "cache": self.cache,
            "overlap_mask": False,
            "single_cls": False,

            # Regularization
            "weight_decay": 0.0005,
            "label_smoothing": 0.0,

            # Output
            "project": self.project,
            "name": self.name,
            "exist_ok": True,
            "save_period": self.save_period,
            "plots": True,

            # Profiling
            "profile": self.profile if torch.cuda.is_available() else False,
        }

    def train(self):
        """Train YOLOv8 with multi-stage strategies if required."""
        args = self._get_train_args()

        # Freeze strategy auto selection
        if self.freeze_strategy == "auto":
            if self.epochs > 80:
                self.freeze_strategy = "partial"
            elif self.epochs > 30:
                self.freeze_strategy = "none"
            else:
                self.freeze_strategy = "none"

        print(f"Training with {self.epochs} epochs, batch size {self.batch_size}, device: {self.device}")
        print(f"Freeze strategy: {self.freeze_strategy}, LR: {self.lr0} → {self.lr0 * self.lrf}")

        if self.freeze_strategy == "full" and self.epochs > 20:
            frozen_epochs = max(1, self.epochs // 4)
            print(f"Stage 1: Training with frozen backbone for {frozen_epochs} epochs")
            self.model.freeze()
            self.model.train(**{**args, "epochs": frozen_epochs})

            print(f"Stage 2: Fine-tuning all layers for {self.epochs - frozen_epochs} epochs")
            self.model.unfreeze()
            self.model.train(**{**args, "epochs": self.epochs - frozen_epochs, "resume": True})

        elif self.freeze_strategy == "partial" and self.epochs > 50:
            stage1 = max(1, self.epochs // 5)
            stage2 = max(1, self.epochs // 3)

            print(f"Stage 1: Training with frozen backbone for {stage1} epochs")
            self.model.freeze()
            self.model.train(**{**args, "epochs": stage1})

            print(f"Stage 2: Partial unfreezing for {stage2} epochs")
            for i, layer in enumerate(self.model.model.model):
                if i >= 10:
                    for param in layer.parameters():
                        param.requires_grad = True
            self.model.train(**{**args, "epochs": stage1 + stage2, "resume": True})

            print(f"Stage 3: Final fine-tuning for {self.epochs - stage1 - stage2} epochs")
            self.model.unfreeze()
            self.model.train(**{**args, "epochs": self.epochs, "resume": True})

        else:
            print(f"Training in a single stage for {self.epochs} epochs")
            self.model.train(**args)

        # Cleanup
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Save dir
        save_dir = Path(self.project) / self.name
        final_model_path = save_dir / "weights" / "best.pt"
        print(f"Training completed. Best model saved at: {final_model_path}")

        return self.model