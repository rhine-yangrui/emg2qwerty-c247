# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader
from torchmetrics import MetricCollection

from emg2qwerty import utils
from emg2qwerty.charset import charset
from emg2qwerty.data import LabelData, WindowedEMGDataset
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import (
    MultiBandRotationInvariantMLP,
    SpectrogramNorm,
    RNNEncoder,
    TemporalConvDownsample,
    TDSConvEncoder,
    TransformerEncoder,
)
from emg2qwerty.transforms import Transform


class WindowedEMGDataModule(pl.LightningDataModule):
    def __init__(
        self,
        window_length: int,
        padding: tuple[int, int],
        batch_size: int,
        num_workers: int,
        train_sessions: Sequence[Path],
        val_sessions: Sequence[Path],
        test_sessions: Sequence[Path],
        train_transform: Transform[np.ndarray, torch.Tensor],
        val_transform: Transform[np.ndarray, torch.Tensor],
        test_transform: Transform[np.ndarray, torch.Tensor],
    ) -> None:
        super().__init__()

        self.window_length = window_length
        self.padding = padding

        self.batch_size = batch_size
        self.num_workers = num_workers

        self.train_sessions = train_sessions
        self.val_sessions = val_sessions
        self.test_sessions = test_sessions

        self.train_transform = train_transform
        self.val_transform = val_transform
        self.test_transform = test_transform

    def setup(self, stage: str | None = None) -> None:
        self.train_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.train_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=True,
                )
                for hdf5_path in self.train_sessions
            ]
        )
        self.val_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.val_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=False,
                )
                for hdf5_path in self.val_sessions
            ]
        )
        self.test_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.test_transform,
                    # Feed the entire session at once without windowing/padding
                    # at test time for more realism
                    window_length=None,
                    padding=(0, 0),
                    jitter=False,
                )
                for hdf5_path in self.test_sessions
            ]
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )

    def test_dataloader(self) -> DataLoader:
        # Test dataset does not involve windowing and entire sessions are
        # fed at once. Limit batch size to 1 to fit within GPU memory and
        # avoid any influence of padding (while collating multiple batch items)
        # in test scores.
        return DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )


class TDSConvCTCModule(pl.LightningModule):
    """`num_bands` / `electrode_channels` describe the input layout
    (T, N, num_bands, electrode_channels, freq); defaults match the full
    two-band, 16-electrode recordings. `in_features` must equal
    electrode_channels * freq_bins."""

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        block_channels: Sequence[int],
        kernel_width: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        num_bands: int = 2,
        electrode_channels: int = 16,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.num_bands, self.electrode_channels = num_bands, electrode_channels

        num_features = self.num_bands * mlp_features[-1]

        # Model
        # inputs: (T, N, bands=2, electrode_channels=16, freq)
        self.model = nn.Sequential(
            # (T, N, bands=2, C=16, freq)
            SpectrogramNorm(channels=self.num_bands * self.electrode_channels),
            # (T, N, bands=2, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.num_bands,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),
            TDSConvEncoder(
                num_features=num_features,
                block_channels=block_channels,
                kernel_width=kernel_width,
            ),
            # (T, N, num_classes)
            nn.Linear(num_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        # Criterion
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)

        # Decoder
        self.decoder = instantiate(decoder)

        # Metrics
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs)

    def _step(
        self, phase: str, batch: dict[str, torch.Tensor], *args, **kwargs
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)  # batch_size

        emissions = self.forward(inputs)

        # Shrink input lengths by an amount equivalent to the conv encoder's
        # temporal receptive field to compute output activation lengths for CTCLoss.
        # NOTE: This assumes the encoder doesn't perform any temporal downsampling
        # such as by striding.
        emission_lengths = self.emission_lengths(
            input_lengths, T_in=inputs.shape[0], T_out=emissions.shape[0]
        )

        loss = self.ctc_loss(
            log_probs=emissions,  # (T, N, num_classes)
            targets=targets.transpose(0, 1),  # (T, N) -> (N, T)
            input_lengths=emission_lengths,  # (N,)
            target_lengths=target_lengths,  # (N,)
        )

        # Decode emissions
        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        # Update metrics
        metrics = self.metrics[f"{phase}_metrics"]
        targets = targets.detach().cpu().numpy()
        target_lengths = target_lengths.detach().cpu().numpy()
        for i in range(N):
            # Unpad targets (T, N) for batch entry
            target = LabelData.from_labels(targets[: target_lengths[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss

    def emission_lengths(
        self, input_lengths: torch.Tensor, T_in: int, T_out: int
    ) -> torch.Tensor:
        """Per-sample output lengths for CTC. Default: no temporal downsampling,
        output shrinks by a constant (the conv receptive field). Override in
        modules that stride/pool in time."""
        return input_lengths - (T_in - T_out)

    def _epoch_end(self, phase: str) -> None:
        metrics = self.metrics[f"{phase}_metrics"]
        self.log_dict(metrics.compute(), sync_dist=True)
        metrics.reset()

    def training_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("train", *args, **kwargs)

    def validation_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("val", *args, **kwargs)

    def test_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("test", *args, **kwargs)

    def on_train_epoch_end(self) -> None:
        self._epoch_end("train")

    def on_validation_epoch_end(self) -> None:
        self._epoch_end("val")

    def on_test_epoch_end(self) -> None:
        self._epoch_end("test")

    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=self.hparams.optimizer,
            lr_scheduler_config=self.hparams.lr_scheduler,
        )


class RNNCTCModule(TDSConvCTCModule):
    """Same front end, loss, decoding and metrics as `TDSConvCTCModule`, but
    the TDS conv encoder is replaced by a recurrent encoder (RNN/LSTM/GRU).
    Optionally a strided conv (`conv_channels`, `conv_kernel`, `conv_stride`)
    downsamples in time before the encoder."""

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        cell_type: str,
        hidden_size: int,
        num_layers: int,
        bidirectional: bool,
        dropout: float,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        conv_channels: int | None = None,
        conv_kernel: int = 1,
        conv_stride: int = 1,
        num_bands: int = 2,
        electrode_channels: int = 16,
    ) -> None:
        self._init_hparams(locals())
        self._build(
            in_features, mlp_features, conv_channels, conv_kernel, conv_stride, decoder,
            make_encoder=lambda nf: RNNEncoder(
                num_features=nf,
                cell_type=cell_type,
                hidden_size=hidden_size,
                num_layers=num_layers,
                bidirectional=bidirectional,
                dropout=dropout,
            ),
        )

    def _init_hparams(self, local_vars: dict) -> None:
        # Skip TDSConvCTCModule.__init__ (it builds the TDS model). Pass hparams
        # explicitly: Lightning's frame inspection can't find them in this case.
        hparams = {k: v for k, v in local_vars.items() if k not in ("self", "__class__")}
        pl.LightningModule.__init__(self)
        self.save_hyperparameters(hparams)
        self.num_bands = hparams.get("num_bands", 2)
        self.electrode_channels = hparams.get("electrode_channels", 16)

    def _build(
        self, in_features, mlp_features, conv_channels, conv_kernel, conv_stride, decoder,
        make_encoder,
    ) -> None:
        num_features = self.num_bands * mlp_features[-1]
        front: list[nn.Module] = [
            SpectrogramNorm(channels=self.num_bands * self.electrode_channels),
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.num_bands,
            ),
            nn.Flatten(start_dim=2),  # (T, N, num_features)
        ]
        self.conv_kernel, self.conv_stride = conv_kernel, conv_stride
        if conv_channels is not None:
            # (T, N, num_features) -> (T', N, conv_channels), T' = (T - k) // s + 1
            front.append(
                TemporalConvDownsample(num_features, conv_channels, conv_kernel, conv_stride)
            )
            num_features = conv_channels
        self.model = nn.Sequential(
            *front,
            make_encoder(num_features),
            nn.Linear(num_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)
        self.decoder = instantiate(decoder)
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def emission_lengths(
        self, input_lengths: torch.Tensor, T_in: int, T_out: int
    ) -> torch.Tensor:
        if self.hparams.get("conv_channels") is None:
            return super().emission_lengths(input_lengths, T_in, T_out)
        # Unpadded strided conv: L_out = floor((L_in - k) / s) + 1
        return torch.div(
            input_lengths - self.conv_kernel, self.conv_stride, rounding_mode="floor"
        ) + 1


class TransformerCTCModule(RNNCTCModule):
    """Like `RNNCTCModule` (same front end, optional strided conv, CTC), with a
    Transformer encoder instead of the recurrent one. `chunk_len` and
    `chunk_context` are in encoder frames (i.e. after any downsampling)."""

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        chunk_len: int,
        chunk_context: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        conv_channels: int | None = None,
        conv_kernel: int = 1,
        conv_stride: int = 1,
        num_bands: int = 2,
        electrode_channels: int = 16,
    ) -> None:
        self._init_hparams(locals())
        self._build(
            in_features, mlp_features, conv_channels, conv_kernel, conv_stride, decoder,
            make_encoder=lambda nf: TransformerEncoder(
                num_features=nf,
                d_model=d_model,
                nhead=nhead,
                num_layers=num_layers,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                chunk_len=chunk_len,
                chunk_context=chunk_context,
            ),
        )


class CNNTDSCTCModule(RNNCTCModule):
    """The TDS encoder behind the same strided-conv front end as the hybrids, to
    separate the effect of the encoder type from that of temporal downsampling.
    `kernel_width` is in downsampled frames."""

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        block_channels: Sequence[int],
        kernel_width: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        conv_channels: int,
        conv_kernel: int = 4,
        conv_stride: int = 4,
        num_bands: int = 2,
        electrode_channels: int = 16,
    ) -> None:
        self._init_hparams(locals())
        self._build(
            in_features, mlp_features, conv_channels, conv_kernel, conv_stride, decoder,
            make_encoder=lambda nf: TDSConvEncoder(
                num_features=nf, block_channels=block_channels, kernel_width=kernel_width
            ),
        )

    def emission_lengths(
        self, input_lengths: torch.Tensor, T_in: int, T_out: int
    ) -> torch.Tensor:
        # strided conv, then each unpadded TDS conv block shrinks time by kernel_width - 1
        shrink = len(self.hparams.block_channels) * (self.hparams.kernel_width - 1)
        return super().emission_lengths(input_lengths, T_in, T_out) - shrink
