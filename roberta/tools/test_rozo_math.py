"""Numeric checks for the RoZO retraction/transport and tangent estimator.

Run from roberta/: python tools/test_rozo_math.py

"""
import sys
from types import SimpleNamespace

import torch

torch.manual_seed(0)

from src.lora import Linear as LoRALinear
from src.dptrainer_aggzo import Trainer

OUT, IN, R = 32, 48, 4

def make_module():
    m = LoRALinear(IN, OUT, r=R, lora_alpha=16)
    m.rozo_init_(0.02)
    # make factors unbalanced on purpose so the retraction has real work to do
    with torch.no_grad():
        m.lora_B.mul_(37.0)
        m.lora_A.mul_(0.11)
    return m

mod1, mod2 = make_module(), make_module()

dummy = SimpleNamespace()
dummy.args = SimpleNamespace(rozo_momentum=0.9)
dummy.rozo_lora_modules = [("layer1", mod1), ("layer2", mod2)]
dummy.rozo_momentum_buffers = {
    "layer1.lora_A": torch.randn(R, IN),
    "layer1.lora_B": torch.randn(OUT, R),
    "layer2.lora_A": torch.randn(R, IN),
    "layer2.lora_B": torch.randn(OUT, R),
}

before = {}
for name, mod in dummy.rozo_lora_modules:
    B, A = mod.lora_B.data.clone(), mod.lora_A.data.clone()
    mA = dummy.rozo_momentum_buffers[f"{name}.lora_A"].clone()
    mB = dummy.rozo_momentum_buffers[f"{name}.lora_B"].clone()
    before[name] = (B @ A, B @ mA + mB @ A)

Trainer.rozo_retract(dummy)

ok = True
for name, mod in dummy.rozo_lora_modules:
    B, A = mod.lora_B.data, mod.lora_A.data
    mA = dummy.rozo_momentum_buffers[f"{name}.lora_A"]
    mB = dummy.rozo_momentum_buffers[f"{name}.lora_B"]
    P0, T0 = before[name]
    prod_err = (B @ A - P0).norm() / P0.norm()
    bal_err = (B.t() @ B - A @ A.t()).norm() / (B.t() @ B).norm()
    trans_err = (B @ mA + mB @ A - T0).norm() / T0.norm()
    offdiag = (B.t() @ B - torch.diag(torch.diagonal(B.t() @ B))).norm() / (B.t() @ B).norm()
    print(f"{name}: product_rel_err={prod_err:.2e}  balance_rel_err={bal_err:.2e}  "
          f"transport_rel_err={trans_err:.2e}  gram_offdiag={offdiag:.2e}")
    ok &= prod_err < 1e-5 and bal_err < 1e-5 and trans_err < 1e-4 and offdiag < 1e-5

# Tangent estimator identity: for a loss linear in W, the central difference of the
# factor perturbation equals <G, s*(B dA + dB A)> exactly (eps^2 cross term cancels).
mod = make_module()
x = torch.randn(5, IN)
C = torch.randn(5, OUT)

def loss(m):
    with torch.no_grad():
        return (m(x) * C).sum()

eps = 1e-3
dA = torch.randn(R, IN)
dB = torch.randn(OUT, R)
with torch.no_grad():
    mod.lora_A += eps * dA; mod.lora_B += eps * dB
    l1 = loss(mod)
    mod.lora_A -= 2 * eps * dA; mod.lora_B -= 2 * eps * dB
    l2 = loss(mod)
    mod.lora_A += eps * dA; mod.lora_B += eps * dB

fd = (l1 - l2) / (2 * eps)
G = x.t() @ C  # dL/dW^T -> <G, tangent> below uses W-effective = s * B A acting as x @ (BA)^T ...
tangent = mod.lora_B @ dA + dB @ mod.lora_A
analytic = mod.scaling * (G * tangent.t()).sum()
est_err = (fd - analytic).abs() / analytic.abs()
print(f"tangent-estimator rel err: {est_err:.2e}")
ok &= est_err < 1e-4

print("ALL OK" if ok else "FAILURES PRESENT")
sys.exit(0 if ok else 1)
