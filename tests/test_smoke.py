"""
冒烟测试：验证模型构建、前向传播、损失计算均可正常运行。

运行方式:
    python tests/test_smoke.py
    # 或
    pytest tests/test_smoke.py -v
"""

import torch
import pytest
from collections import OrderedDict

# ─── 确保项目包可导入 ───
from pmhcuni.model import PmhcuniModel, EnsemblePmhcuniModel
from pmhcuni.metrics import GroupAveragePrecision


# ────────────────────────────────────────────
# Test 1: ESM C backbone 加载
# ────────────────────────────────────────────
def test_esmc_backbone_loads():
    """验证 ESM C 300M 预训练模型可以正常加载。"""
    from esm.models.esmc import ESMC

    model = ESMC.from_pretrained("esmc_300m", device=torch.device("cpu"))
    assert model is not None
    print("✅ ESM C 300M backbone 加载成功")

    # 验证 tokenizer
    tokenizer = model.tokenizer
    tokens = tokenizer.encode("ACDEFGHIKLMNPQRSTVWY")
    print(f"   Tokenized 20 标准氨基酸 → {len(tokens)} tokens")
    assert len(tokens) > 20  # 包含 BOS/EOS


# ────────────────────────────────────────────
# Test 2: PmhcuniModel 构建 + 前向传播
# ────────────────────────────��───────────────
def test_model_forward():
    """验证模型构建和前向传播。"""
    model = PmhcuniModel(
        esmc_model_name="esmc_300m",
        hidden_dim=256,
        freeze_backbone=True,  # 冻结 backbone 以加速测试
    )
    model.eval()

    # 使用 tokenizer 构造一个假输入
    tokenizer = model.tokenizer
    peptide = "SIINFEKL"  # 经典 OVA 表位
    tokens = tokenizer.encode(peptide)
    tokens_tensor = torch.tensor([tokens], dtype=torch.long)  # (1, L)

    print(f"   输入 peptide: {peptide}")
    print(f"   Token IDs:    {tokens}")
    print(f"   Tensor shape: {tokens_tensor.shape}")

    with torch.no_grad():
        logits = model(tokens_tensor)

    print(f"   输出 logits shape: {logits.shape}")
    assert logits.shape == (1, 1), f"Expected (1, 1), got {logits.shape}"

    prob = torch.sigmoid(logits).item()
    print(f"   预测概率: {prob:.4f}")
    print("✅ 前向传播成功")


# ────────────────────────────────────────────
# Test 3: 前向传播 + 返回特征
# ────────────────────────────────────────────
def test_model_forward_with_features():
    """验证返回特征的前向传播。"""
    model = PmhcuniModel(
        esmc_model_name="esmc_300m",
        hidden_dim=256,
        freeze_backbone=True,
    )
    model.eval()

    tokenizer = model.tokenizer
    peptides = ["SIINFEKL", "GILGFVFTL", "NLVPMVATV"]
    
    all_tokens = []
    max_len = 0
    for pep in peptides:
        toks = tokenizer.encode(pep)
        all_tokens.append(toks)
        max_len = max(max_len, len(toks))

    # 手动 padding
    pad_id = tokenizer.pad_token_id
    padded = []
    for toks in all_tokens:
        padded.append(toks + [pad_id] * (max_len - len(toks)))
    tokens_tensor = torch.tensor(padded, dtype=torch.long)  # (3, max_len)

    print(f"   Batch size: {len(peptides)}, Max len: {max_len}")
    print(f"   Tensor shape: {tokens_tensor.shape}")

    with torch.no_grad():
        logits, feats = model(tokens_tensor, return_feats=True)

    print(f"   Logits shape: {logits.shape}")
    print(f"   Features shape: {feats.shape}")
    assert logits.shape == (3, 1)
    assert feats.shape == (3, 2 * 960)  # CLS + mean embedding for esmc_300m (2 * d_model)
    print("✅ 批量前向传播 + 特征返回成功")


# ────────────────────────────────────────────
# Test 4: 损失计算
# ────────────────────────────────────────────
def test_loss_computation():
    """验证损失计算可以正常进行。"""
    model = PmhcuniModel(
        esmc_model_name="esmc_300m",
        hidden_dim=256,
        freeze_backbone=True,
    )

    tokenizer = model.tokenizer
    tokens = torch.tensor(
        [tokenizer.encode("SIINFEKL")], dtype=torch.long
    )
    labels = torch.tensor([1.0])

    logits = model(tokens)
    loss = model.compute_loss(logits, labels)

    print(f"   Logits: {logits.item():.4f}")
    print(f"   Loss:   {loss.item():.4f}")
    assert loss.item() > 0
    assert not torch.isnan(loss)
    print("✅ 损失计算正常")


# ────────────────────────────────────────────
# Test 5: 反��传播（梯度检查）
# ────────────────────────────────────────────
def test_backward_pass():
    """验证梯度可以正常回传到分类头。"""
    model = PmhcuniModel(
        esmc_model_name="esmc_300m",
        hidden_dim=256,
        freeze_backbone=True,  # 仅分类头有梯度
    )
    model.train()

    tokenizer = model.tokenizer
    tokens = torch.tensor(
        [tokenizer.encode("SIINFEKL")], dtype=torch.long
    )
    labels = torch.tensor([1.0])

    logits = model(tokens)
    loss = model.compute_loss(logits, labels)
    loss.backward()

    # 检查分类头有梯度
    has_grad = False
    for name, param in model.classifier.named_parameters():
        if param.grad is not None and param.grad.abs().sum() > 0:
            has_grad = True
            print(f"   ✓ {name}: grad norm = {param.grad.norm():.6f}")

    assert has_grad, "分类头应该有梯度"

    # 检查 backbone 没有梯度（因为 freeze_backbone=True）
    for name, param in model.backbone.named_parameters():
        assert param.grad is None or param.grad.abs().sum() == 0, \
            f"Backbone 参数 {name} 不应该有梯度"

    print("✅ 反向传播正常，梯度仅存在于分类头")


# ────────────────────────────────────────────
# Test 6: Metrics 计算
# ────────────────────────────────────────────
def test_metrics():
    """验证 GroupAveragePrecision 指标计算。"""
    groups = OrderedDict({0: "HLA-A0201", 1: "HLA-B0702"})
    metric = GroupAveragePrecision(groups=groups)

    # 模拟数据
    preds = torch.tensor([0.9, 0.1, 0.8, 0.2, 0.7, 0.3])
    targets = torch.tensor([1, 0, 1, 0, 1, 0])
    group_ids = torch.tensor([0, 0, 0, 1, 1, 1])

    metric(preds, targets, group_ids)
    result = metric.compute()

    print(f"   Group APs: {result}")
    assert "HLA-A0201" in result
    assert "HLA-B0702" in result
    assert all(0 <= v <= 1 for v in result.values())
    print("✅ 指标计算正常")


# ────────────────────────────────────────────
# Test 7: Metrics 支持 bf16
# ────────────────────────────────────────────
def test_metrics_bf16():
    """验证 bf16 预测值可以正常计算指标。"""
    groups = OrderedDict({0: "HLA-A0201", 1: "HLA-B0702"})
    metric = GroupAveragePrecision(groups=groups)

    preds = torch.tensor([0.9, 0.1, 0.8, 0.2, 0.7, 0.3], dtype=torch.bfloat16)
    targets = torch.tensor([1, 0, 1, 0, 1, 0], dtype=torch.long)
    group_ids = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)

    metric(preds, targets, group_ids)
    result = metric.compute()

    print(f"   Group APs (bf16): {result}")
    assert "HLA-A0201" in result
    assert "HLA-B0702" in result
    assert all(0 <= v <= 1 for v in result.values())
    print("✅ bf16 指标计算正常")


# ────────────────────────────────────────────
# Main
# ────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  pMHC-uni 冒烟测试")
    print("=" * 60)
    print()

    test_esmc_backbone_loads()
    print()
    test_model_forward()
    print()
    test_model_forward_with_features()
    print()
    test_loss_computation()
    print()
    test_backward_pass()
    print()
    test_metrics()

    print()
    print("=" * 60)
    print("  所有测试通过! 🎉")
    print("=" * 60)
