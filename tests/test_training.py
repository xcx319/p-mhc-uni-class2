"""
使用模拟数据测试完整训练流程。

运行方式:
    python tests/test_train_mock.py
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
import csv
import tempfile
import yaml

import torch
import pytorch_lightning as pl
from collections import OrderedDict

from munis_esmc.model import MunisESMCModel
from munis_esmc.data import MunisESMCDataset


# 标准氨基酸
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def generate_random_peptide(min_len=8, max_len=15):
    import random
    length = random.randint(min_len, max_len)
    return "".join(random.choices(AMINO_ACIDS, k=length))


def create_mock_data(path: str, n_samples: int = 200):
    """创建模拟的 EL 数据 CSV。"""
    import random

    alleles = ["HLA-A0201", "HLA-B0702", "HLA-A0101"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["pep", "mhc", "label"])
        writer.writeheader()
        for _ in range(n_samples):
            writer.writerow({
                "pep": generate_random_peptide(),
                "mhc": random.choice(alleles),
                "label": random.randint(0, 1),
            })
    print(f"✅ 生成了 {n_samples} 条模拟数据 → {path}")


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
        dataset = MunisESMCDataset(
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
        model = MunisESMCModel(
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

        loaded_model = MunisESMCModel.load_from_checkpoint(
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

    print("\n" + "=" * 60)
    print("  所有训练测试通过! 🎉")
    print("=" * 60)


if __name__ == "__main__":
    main()
