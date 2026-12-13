"""Stochastic depth with a schedule over time and depth, trained with R-Drop.

    python examples/03_schedules_and_consistency.py
"""
from __future__ import annotations

from _toy import NOTICE, make_data, risk, tr

import torch
from torch import nn

from torchregularizer import losses, penalties
from torchregularizer import schedulers as S


class Block(nn.Module):
    """A residual block whose branch can be dropped."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.branch = nn.Sequential(nn.Linear(width, width), nn.ReLU(), tr.Dropout(0.1), nn.Linear(width, width))
        self.drop_path = tr.DropPath()

    def forward(self, x):
        return x + self.drop_path(self.branch(x))


def main() -> None:
    print(NOTICE)
    (x, y), held_out = make_data()
    torch.manual_seed(0)
    depth, steps = 6, 300
    model = nn.Sequential(nn.Linear(20, 32), *[Block(32) for _ in range(depth)], nn.Linear(32, 4))

    # drop rates grow linearly with depth up to 0.2 and are switched off after the first 30% of training
    paths = S.find_regularizers(model, tr.DropPath)
    scheduler = S.RegularizationScheduler(paths, S.EarlySchedule(1.0, cutoff=0.3, shape="constant"),
                                          total_steps=steps, scale=S.depth_profile(depth, 0.2))
    optimizer = torch.optim.AdamW(penalties.decay_groups(model, weight_decay=0.05), lr=3e-3)

    model.train()
    for step in range(steps):
        optimizer.zero_grad()
        logits1, logits2 = losses.two_passes(model, x)             # two passes, two masks
        loss, task, divergence = tr.rdrop_loss(logits1, logits2, y, alpha=1.0, return_parts=True)
        loss.backward()
        optimizer.step()
        if step in (0, 89, 90, steps - 1):
            rates = ", ".join(f"{rate:.2f}" for rate in scheduler.current())
            print(f"step {step:>3}: drop-path rates [{rates}]   task {task.item():.3f}   "
                  f"symmetric KL {divergence.item():.4f}")
        scheduler.step()
    print(f"loss on the training data {risk(model.eval(), (x, y)):.4f}, on held-out data "
          f"{risk(model, held_out):.4f}")
    print("(a deep network on 512 examples overfits; the example shows the mechanics of schedules and R-Drop)")


if __name__ == "__main__":
    main()
