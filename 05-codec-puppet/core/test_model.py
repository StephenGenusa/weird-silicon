"""Checks for selection gradients, streamable smoothing and exact field rates."""

import unittest

import numpy as np
import torch

import avc
import model as m


class TestModel(unittest.TestCase):
    def test_hard_forward_soft_backward(self):
        torch.manual_seed(1)
        mb = np.arange(256).reshape(16, 16)[9:12, 5:11].flatten()
        init = torch.rand(256, 384)
        sim = m.Simulator(init, mb, init[mb])
        scores = torch.randn(10, m.K, requires_grad=True)
        out = sim(scores.softmax(-1))
        target = (init[m.layout()[scores.argmax(1)]] * 255).round() / 255
        torch.testing.assert_close(out, target, rtol=0, atol=0)
        (out.square().mean() + m.seam_loss(m.y_plane(out), m.y_plane(target), sim.bg)).backward()
        for grad in (sim.atlas.grad, scores.grad):
            assert torch.isfinite(grad).all() and grad.abs().sum() > 0
        assert len(np.unique(m.layout())) == 18 * m.K
        for k, field in enumerate(m.layout()):
            syntax, _ = avc.commands(mb, field)
            p = avc.picture(0, syntax)
            assert sim.rate[k] == 8 * len(p)
            assert avc.verify_p(p, 0, mb, field) == 18

    def test_streaming(self):
        torch.manual_seed(3)
        x = torch.randn(16, 4, 80)
        features = m.window(x)
        assert torch.equal(features[0], x[:3].flatten())
        net = m.Audio().eval()
        h = None
        scores = []
        for row in features:
            s, h = net(row[None, None], h)
            scores.append(s[0, 0])
        torch.testing.assert_close(torch.stack(scores), net(features[None])[0][0])
        for alpha in (0, 0.38, 0.58):
            replay = torch.stack(
                [
                    m.smooth(torch.stack(scores[max(i - 3, 0) : i + 1]), alpha)[-1]
                    for i in range(len(scores))
                ]
            )
            assert torch.equal(replay, m.smooth(torch.stack(scores), alpha))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
