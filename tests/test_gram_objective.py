import math
import unittest

import torch

from emouid.modules import PrototypeGramUnity


class GramObjectiveTest(unittest.TestCase):
    def setUp(self):
        self.module = PrototypeGramUnity(5, (-1., 0., 1.), 2, 0.3, 0.5, 0.9, 1., 1e-8).double()
        rng = torch.Generator().manual_seed(17)
        self.x = {m: torch.randn(4, 5, generator=rng, dtype=torch.double)
                  for m in ('language', 'acoustic', 'vision')}

    def loss(self):
        return self.module(self.x, torch.zeros(4), update_prototypes=False)['gram']

    def test_prototype_ema_with_empty_and_nonempty_assignments(self):
        m = self.module
        m.epsilon = 0.01
        old = m.prototypes.clone()
        q = torch.softmax(self.x['language'][:, :3], dim=1)
        assignments = torch.zeros_like(q, dtype=torch.long)
        means = torch.stack(list(self.x.values())).mean(0)
        centroids = q.T @ means / (q.sum(0)[:, None] + m.epsilon)
        m._update_prototypes(self.x, q, assignments)
        torch.testing.assert_close(m.prototypes[:, 0], 0.9 * old[:, 0] + 0.1 * centroids)
        torch.testing.assert_close(m.prototypes[:, 1], 0.9 * old[:, 1])

    def test_coincident_pairs(self):
        self.x['vision'] = self.x['acoustic'].clone()
        self.assertAlmostEqual(self.loss().item(), 2 * math.log(4), places=10)

    def test_row_and_column_partition_functions(self):
        u = {k: torch.nn.functional.normalize(v) for k, v in self.x.items()}
        scores = torch.empty(4, 4, dtype=torch.double)
        for i in range(4):
            for j in range(4):
                triple = torch.stack([u['language'][i], u['vision'][j], u['acoustic'][j]])
                scores[i, j] = -(triple @ triple.T).det() / self.module.gram_temperature
        expected = (scores.logsumexp(1) + scores.logsumexp(0) - 2 * scores.diag()).mean()
        torch.testing.assert_close(self.loss(), expected)
