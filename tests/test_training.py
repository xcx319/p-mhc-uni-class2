"""
使用模拟数据测试完整训练流程。

运行方式:
    python tests/test_training.py
    # 或
    pytest tests/test_training.py -v
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
import csv
import random
import tempfile
import yaml

import torch
import pytorch_lightning as pl
import pytest
from collections import OrderedDict

from pmhcuni.model import PmhcuniModel
from pmhcuni.data import PmhcuniDataset, BalancedBatchSampler, BagDataset, CombinedBagDataset, Stage2DataModule, bag_collate_fn
from esm.tokenization import EsmSequenceTokenizer


def _esmc_model_available():
    """Check if the ESM C 300M model is available locally."""
    try:
        from esm.models.esmc import ESMC
        ESMC.from_pretrained("esmc_300m", device=torch.device("cpu"))
        return True
    except Exception:
        return False


requires_esmc = pytest.mark.skipif(
    not _esmc_model_available(),
    reason="ESM C 300M model not available locally (offline mode)",
)


# 标准氨基酸
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def generate_random_peptide(min_len=8, max_len=15):
    length = random.randint(min_len, max_len)
    return "".join(random.choices(AMINO_ACIDS, k=length))


def create_mock_data(path: str, n_samples: int = 200):
    """创建模拟的 EL 数据 CSV。"""
    alleles = ["HLA-A0201", "HLA-B0702", "HLA-A0101"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sequence", "mhc", "label"])
        writer.writeheader()
        for _ in range(n_samples):
            writer.writerow({
                "sequence": generate_random_peptide(),
                "mhc": random.choice(alleles),
                "label": random.randint(0, 1),
            })
    print(f"✅ 生成了 {n_samples} 条模拟数据 → {path}")


def create_mock_sa_csv(path: str, n_samples: int = 100, alleles=None):
    """Create a mock SA CSV (sequence, mhc, label)."""
    if alleles is None:
        alleles = ["HLA-A0201", "HLA-B0702", "HLA-A0101"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sequence", "mhc", "label"])
        writer.writeheader()
        for _ in range(n_samples):
            writer.writerow({
                "sequence": generate_random_peptide(),
                "mhc": random.choice(alleles),
                "label": random.randint(0, 1),
            })


def create_mock_ma_csv(path: str, n_samples: int = 80, alleles=None, min_k=2, max_k=4):
    """Create a mock MA CSV (sequence, mhc as comma-sep list, label=1)."""
    if alleles is None:
        alleles = ["HLA-A0201", "HLA-B0702", "HLA-A0101"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sequence", "mhc", "label"])
        writer.writeheader()
        for _ in range(n_samples):
            k = random.randint(min_k, min(max_k, len(alleles)))
            chosen = random.sample(alleles, k)
            writer.writerow({
                "sequence": generate_random_peptide(),
                "mhc": ",".join(chosen),
                "label": 1,
            })


# ────────────────────────────────────────────────────────────────────────────
# Pytest tests for MA / Stage-2
# ────────────────────────────────────────────────────────────────────────────

ALLELE_SEQUENCES = OrderedDict({
    "HLA-A0201": "MAVMAPRTLLLLLSGALALTQTWA" + "A" * 10,
    "HLA-B0702": "MRVTAPRTLLLLSGALALTETWAG" + "A" * 10,
    "HLA-A0101": "MAVMAPRTLLLLLSGALALTQTWB" + "A" * 10,
})
K_MAX = 4


def test_bag_dataset_sa_shapes():
    """BagDataset with SA records yields correct shapes and bag_mask."""
    tokenizer = EsmSequenceTokenizer()
    records = [
        {"sequence": "SIINFEKL", "mhc": "HLA-A0201", "label": "1"},
        {"sequence": "GILGFVFTL", "mhc": "HLA-B0702", "label": "0"},
    ]
    ds = BagDataset(
        records=records,
        allele_sequences=ALLELE_SEQUENCES,
        tokenizer=tokenizer,
        k_max=K_MAX,
        is_sa=True,
    )
    assert len(ds) == 2
    sample = ds[0]
    # sequence_tokens shape: (K_MAX, L)
    assert sample["sequence_tokens"].shape[0] == K_MAX
    # Only first candidate is valid
    assert sample["bag_mask"][0].item() == True
    assert sample["bag_mask"][1].item() == False
    assert sample["is_sa"].item() == True
    print("✅ BagDataset SA shapes correct")


def test_bag_dataset_ma_shapes():
    """BagDataset with MA records yields correct shapes and bag_mask."""
    tokenizer = EsmSequenceTokenizer()
    records = [
        {"sequence": "SIINFEKL", "mhc": "HLA-A0201,HLA-B0702", "label": "1"},
        {"sequence": "GILGFVFTL", "mhc": "HLA-A0201,HLA-B0702,HLA-A0101", "label": "1"},
    ]
    ds = BagDataset(
        records=records,
        allele_sequences=ALLELE_SEQUENCES,
        tokenizer=tokenizer,
        k_max=K_MAX,
        is_sa=False,
    )
    assert len(ds) == 2

    # First sample: 2 alleles
    s0 = ds[0]
    assert s0["sequence_tokens"].shape[0] == K_MAX
    assert s0["bag_mask"][:2].all().item() == True
    assert s0["bag_mask"][2].item() == False
    assert s0["is_sa"].item() == False

    # Second sample: 3 alleles
    s1 = ds[1]
    assert s1["bag_mask"][:3].all().item() == True
    assert s1["bag_mask"][3].item() == False
    print("✅ BagDataset MA shapes correct")


def test_combined_bag_dataset():
    """CombinedBagDataset has correct length and SA upsampling."""
    tokenizer = EsmSequenceTokenizer()
    sa_records = [
        {"sequence": "SIINFEKL", "mhc": "HLA-A0201", "label": "1"},
        {"sequence": "GILGFVFTL", "mhc": "HLA-B0702", "label": "0"},
    ]
    ma_records = [
        {"sequence": "NLVPMVATV", "mhc": "HLA-A0201,HLA-B0702", "label": "1"},
    ]
    kw = dict(allele_sequences=ALLELE_SEQUENCES, tokenizer=tokenizer, k_max=K_MAX)
    sa_ds = BagDataset(sa_records, is_sa=True, **kw)
    ma_ds = BagDataset(ma_records, is_sa=False, **kw)

    # sa_repeat=3 → 2*3 SA + 1 MA = 7
    combined = CombinedBagDataset(sa_ds, ma_ds, sa_repeat=3)
    assert len(combined) == 7

    # All SA items have is_sa=True
    sa_count = sum(combined[i]["is_sa"].item() for i in range(len(combined)))
    ma_count = sum(not combined[i]["is_sa"].item() for i in range(len(combined)))
    assert sa_count == 6
    assert ma_count == 1
    print("✅ CombinedBagDataset length and is_sa flags correct")


def test_bag_collate_fn():
    """bag_collate_fn stacks samples into correct batch shapes."""
    tokenizer = EsmSequenceTokenizer()
    records = [
        {"sequence": "SIINFEKL", "mhc": "HLA-A0201", "label": "1"},
        {"sequence": "GILGFVFTL", "mhc": "HLA-B0702", "label": "0"},
        {"sequence": "NLVPMVATV", "mhc": "HLA-A0201,HLA-B0702", "label": "1"},
    ]
    # Mix: first two as SA, third as MA
    sa_ds = BagDataset(records[:2], allele_sequences=ALLELE_SEQUENCES, tokenizer=tokenizer, k_max=K_MAX, is_sa=True)
    ma_ds = BagDataset(records[2:], allele_sequences=ALLELE_SEQUENCES, tokenizer=tokenizer, k_max=K_MAX, is_sa=False)
    combined = CombinedBagDataset(sa_ds, ma_ds, sa_repeat=1)

    dl = torch.utils.data.DataLoader(combined, batch_size=3, collate_fn=bag_collate_fn)
    batch = next(iter(dl))

    B = 3
    assert batch["sequence_tokens"].shape[:2] == (B, K_MAX)
    assert batch["bag_mask"].shape == (B, K_MAX)
    assert batch["label"].shape == (B,)
    assert batch["is_sa"].shape == (B,)
    print("✅ bag_collate_fn shapes correct")


@requires_esmc
def test_stage2_fast_dev_run():
    """Stage-2 combined SA+MA training with fast_dev_run succeeds."""
    with tempfile.TemporaryDirectory() as tmpdir:
        sa_path = os.path.join(tmpdir, "sa.csv")
        ma_path = os.path.join(tmpdir, "ma.csv")
        create_mock_sa_csv(sa_path, n_samples=100)
        create_mock_ma_csv(ma_path, n_samples=80)

        dm = Stage2DataModule(
            sa_path=sa_path,
            ma_path=ma_path,
            allele_sequences=ALLELE_SEQUENCES,
            batch_size=8,
            num_workers=0,
            sa_repeat=2,
            k_max=K_MAX,
        )
        dm.prepare_data()
        dm.setup()

        # Check training batch shape
        train_dl = dm.train_dataloader()
        batch = next(iter(train_dl))
        assert "bag_mask" in batch
        assert batch["sequence_tokens"].ndim == 3   # (B, K_max, L)
        assert batch["bag_mask"].ndim == 2          # (B, K_max)
        assert batch["is_sa"].ndim == 1             # (B,)

        # Check val batch shape (flat SA)
        val_dl = dm.val_dataloader()
        val_batch = next(iter(val_dl))
        assert "sequence_tokens" in val_batch
        assert val_batch["sequence_tokens"].ndim == 2  # (B, L) flat
        assert "groups" in val_batch

        # Fast dev run training
        model = PmhcuniModel(
            esmc_model_name="esmc_300m",
            hidden_dim=256,
            freeze_backbone=True,
            allele_sequences=ALLELE_SEQUENCES,
        )
        trainer = pl.Trainer(
            max_epochs=1,
            fast_dev_run=2,
            accelerator="cpu",
            devices=1,
            enable_checkpointing=False,
            logger=False,
        )
        trainer.fit(model, datamodule=dm)
        print("✅ Stage-2 fast_dev_run training succeeded")


def test_balance_sampling_distribution():
    """BalancedBatchSampler should produce batches with ~pos_frac_target positives."""
    import tempfile

    pos_frac_target = 0.2  # target: ~20% positives (neg:pos ≈ 4:1)

    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = os.path.join(tmpdir, "imbalanced.csv")

        # Create heavily imbalanced data: ~2% positives (mimicking real SA data)
        n_total = 1000
        n_pos = 20
        alleles = ["HLA-A0201", "HLA-B0702", "HLA-A0101"]
        with open(data_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["sequence", "mhc", "label"])
            writer.writeheader()
            for i in range(n_total):
                label = 1 if i < n_pos else 0
                writer.writerow({
                    "sequence": generate_random_peptide(),
                    "mhc": alleles[i % len(alleles)],
                    "label": label,
                })

        dm = PmhcuniDataset(
            path=data_path,
            allele_sequences=ALLELE_SEQUENCES,
            batch_size=32,
            num_workers=0,
            balance_sampling=True,
            pos_frac_target=pos_frac_target,
        )
        dm.prepare_data()
        dm.setup()

        train_dl = dm.train_dataloader()
        # Check that the DataLoader uses BalancedBatchSampler
        assert isinstance(train_dl.batch_sampler, BalancedBatchSampler), (
            f"Expected BalancedBatchSampler, got {type(train_dl.batch_sampler)}"
        )

        # Collect labels from the first 20 batches and check positive fraction
        total_labels = []
        for i, batch in enumerate(train_dl):
            total_labels.extend(batch["label"].tolist())
            if i >= 19:
                break

        pos_frac_actual = sum(1 for l in total_labels if l > 0.5) / max(len(total_labels), 1)
        # Allow ±10% tolerance around the target
        assert abs(pos_frac_actual - pos_frac_target) < 0.10, (
            f"Expected pos_frac ≈ {pos_frac_target:.2f}, got {pos_frac_actual:.2f}"
        )
        print(f"✅ Balance sampling: actual pos_frac={pos_frac_actual:.3f} "
              f"(target={pos_frac_target:.2f})")


def test_balance_sampling_disabled_by_default():
    """Without balance_sampling, DataLoader uses shuffle (default behaviour)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = os.path.join(tmpdir, "mock.csv")
        create_mock_data(data_path, n_samples=200)

        dm = PmhcuniDataset(
            path=data_path,
            allele_sequences=ALLELE_SEQUENCES,
            batch_size=16,
            num_workers=0,
        )
        dm.prepare_data()
        dm.setup()

        train_dl = dm.train_dataloader()
        # shuffle=True uses RandomSampler, not BalancedBatchSampler
        assert not isinstance(
            train_dl.batch_sampler, BalancedBatchSampler
        ), "balance_sampling=False should not use BalancedBatchSampler"
        print("✅ Default DataLoader (no balance_sampling) uses random shuffle")


def test_training_build_datamodule():
    """Verify training.py build_datamodule creates a working Stage-1 DataModule."""
    from training import build_datamodule

    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = os.path.join(tmpdir, "mock.csv")
        create_mock_data(data_path, n_samples=200)

        data_cfg = {
            "path": data_path,
            "batch_size": 16,
            "num_workers": 0,
            "min_epitope_len": 8,
            "max_epitope_len": 15,
        }
        dm = build_datamodule(data_cfg, ALLELE_SEQUENCES)

        train_dl = dm.train_dataloader()
        batch = next(iter(train_dl))
        assert "sequence_tokens" in batch
        assert "label" in batch
        assert "groups" in batch
        assert batch["sequence_tokens"].ndim == 2
        assert batch["label"].ndim == 1
        print("✅ training.py build_datamodule works correctly")


def test_training_build_datamodule_stage2():
    """Verify training.py build_datamodule creates a Stage-2 DataModule."""
    from training import build_datamodule

    with tempfile.TemporaryDirectory() as tmpdir:
        sa_path = os.path.join(tmpdir, "sa.csv")
        ma_path = os.path.join(tmpdir, "ma.csv")
        create_mock_sa_csv(sa_path, n_samples=100)
        create_mock_ma_csv(ma_path, n_samples=80)

        data_cfg = {
            "sa_path": sa_path,
            "ma_path": ma_path,
            "batch_size": 8,
            "num_workers": 0,
            "sa_repeat": 2,
            "k_max": K_MAX,
        }
        dm = build_datamodule(data_cfg, ALLELE_SEQUENCES)

        train_dl = dm.train_dataloader()
        batch = next(iter(train_dl))
        assert "bag_mask" in batch
        assert batch["sequence_tokens"].ndim == 3
        assert batch["is_sa"].ndim == 1
        print("✅ training.py build_datamodule Stage-2 works correctly")


def main():
    print("=" * 60)
    print("  模拟数据训练测试")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        # ── 生成模拟数据 ──
        data_path = os.path.join(tmpdir, "mock_el_train.csv")
        create_mock_data(data_path, n_samples=200)

        # ── 模拟 allele 序列 ──
        allele_sequences = OrderedDict({
            "HLA-A0201": "MAVMAPRTLLLLLSGALALTQTWA" + "A" * 10,
            "HLA-B0702": "MRVTAPRTLLLLSGALALTETWAG" + "A" * 10,
            "HLA-A0101": "MAVMAPRTLLLLLSGALALTQTWB" + "A" * 10,
        })

        # ── 构建 DataModule ──
        print("\n📦 构建 DataModule...")
        dataset = PmhcuniDataset(
            path=data_path,
            allele_sequences=allele_sequences,
            batch_size=16,
            num_workers=0,
            min_epitope_len=8,
            max_epitope_len=15,
        )
        dataset.prepare_data()
        dataset.setup()

        # 检查 DataLoader
        train_dl = dataset.train_dataloader()
        batch = next(iter(train_dl))
        print(f"   Batch keys:  {list(batch.keys())}")
        print(f"   Tokens shape: {batch['sequence_tokens'].shape}")
        print(f"   Labels shape: {batch['label'].shape}")
        print(f"   Groups shape: {batch['groups'].shape}")

        # ── 构建模型 ──
        print("\n🏗️  构建模型...")
        model = PmhcuniModel(
            esmc_model_name="esmc_300m",
            hidden_dim=256,
            lr=1e-3,
            lr_backbone=1e-5,
            freeze_backbone=True,  # 冻结 backbone 加速测试
            allele_sequences=allele_sequences
        )
        print(f"   模型 d_model: {model.d_model}")

        # ── 快速训练 ──
        print("\n🚀 开始 fast_dev_run 训练...")
        trainer = pl.Trainer(
            max_epochs=1,
            fast_dev_run=2,         # 只跑 2 个 batch
            accelerator="auto",
            devices=1,
            enable_checkpointing=False,
            logger=False,
        )
        trainer.fit(model, datamodule=dataset)

        print("\n✅ 训练流程测试通过!")

        # ── 保存并重新加载 checkpoint ──
        print("\n💾 测试 Checkpoint 保存/加载...")
        ckpt_path = os.path.join(tmpdir, "test_model.ckpt")
        trainer.save_checkpoint(ckpt_path)
        print(f"   已保存 → {ckpt_path}")

        loaded_model = PmhcuniModel.load_from_checkpoint(
            ckpt_path,
            allele_sequences=allele_sequences,
        )
        loaded_model.eval()
        print("   重新加载成功!")

        # 验证加载后的模型可以推理
        with torch.no_grad():
            test_tokens = batch["sequence_tokens"][:2]
            logits = loaded_model(test_tokens)
            print(f"   加载模型推理 logits: {logits.squeeze().tolist()}")

        print("\n✅ Checkpoint 保存/加载测试通过!")

    # ── Stage-2 tests ──
    print("\n" + "=" * 60)
    print("  Stage-2 MA/MIL 测试")
    print("=" * 60)
    test_bag_dataset_sa_shapes()
    print()
    test_bag_dataset_ma_shapes()
    print()
    test_combined_bag_dataset()
    print()
    test_bag_collate_fn()
    print()
    test_stage2_fast_dev_run()

    print("\n" + "=" * 60)
    print("  所有训练测试通过! 🎉")
    print("=" * 60)


if __name__ == "__main__":
    main()
