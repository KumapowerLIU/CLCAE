"""CLCAE's 20.4.11 Ranger optimizer, ported to current PyTorch.

RAdam, Lookahead and gradient centralization. Adapted from
https://github.com/lessw2020/Ranger-Deep-Learning-Optimizer and the CLCAE fork.
"""

import math
from functools import lru_cache

import torch
from torch.optim import Optimizer


@lru_cache(maxsize=32)
def _rectification(step, beta1, beta2, threshold):
    # Shared by the parameters at this step. Cache only pure scalar arithmetic.
    power = beta2**step
    limit = 2 / (1 - beta2) - 1
    n = limit - 2 * step * power / (1 - power)
    if n <= threshold:
        return False, 1 / (1 - beta1**step)
    scale = math.sqrt((1 - power) * (n - 4) / (limit - 4) * (n - 2) / n * limit / (limit - 2))
    return True, scale / (1 - beta1**step)


class Ranger(Optimizer):
    """Use the original defaults, update order and optimizer state keys."""

    def __init__(
        self,
        params,
        lr=1e-3,
        alpha=0.5,
        k=6,
        N_sma_threshhold=5,
        betas=(0.95, 0.999),
        eps=1e-5,
        weight_decay=0,
        use_gc=True,
        gc_conv_only=False,
    ):
        if not 0 <= alpha <= 1 or k < 1 or lr <= 0 or eps <= 0:
            raise ValueError("Ranger requires 0 <= alpha <= 1, k >= 1 and positive lr and eps")
        super().__init__(
            params,
            {
                "lr": lr,
                "alpha": alpha,
                "k": k,
                "step_counter": 0,
                "betas": betas,
                "N_sma_threshhold": N_sma_threshhold,
                "eps": eps,
                "weight_decay": weight_decay,
                "use_gc": use_gc,
                "gc_conv_only": gc_conv_only,
            },
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                if grad.is_sparse:
                    raise RuntimeError("Ranger does not support sparse gradients")
                value = p.float()
                state = self.state[p]
                if not state:
                    state.update(
                        step=0,
                        exp_avg=torch.zeros_like(value),
                        exp_avg_sq=torch.zeros_like(value),
                        slow_buffer=p.clone(),
                    )
                state["step"] += 1
                step = state["step"]
                avg = state["exp_avg"] = state["exp_avg"].float()
                var = state["exp_avg_sq"] = state["exp_avg_sq"].float()
                if group.get("use_gc", True) and grad.ndim > (
                    3 if group.get("gc_conv_only") else 1
                ):
                    grad.sub_(grad.mean(dim=tuple(range(1, grad.ndim)), keepdim=True))
                var.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                avg.mul_(beta1).add_(grad, alpha=1 - beta1)

                rectify, scale = _rectification(step, beta1, beta2, group["N_sma_threshhold"])
                if group["weight_decay"]:
                    value.add_(value, alpha=-group["weight_decay"] * lr)
                if rectify:
                    value.addcdiv_(avg, var.sqrt().add_(group["eps"]), value=-scale * lr)
                else:
                    value.add_(avg, alpha=-scale * lr)
                p.copy_(value)

                if step % group["k"] == 0:
                    slow = state["slow_buffer"]
                    slow.add_(p - slow, alpha=group["alpha"])
                    p.copy_(slow)
        return loss
