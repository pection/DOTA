import itertools

import torch

from dota.crf import CRF


def brute_force(crf, emissions):
    """Scores of every label sequence for one sample."""
    _, t_len, c = emissions.shape
    seqs = torch.tensor(list(itertools.product(range(c), repeat=t_len)))
    scores = crf.score(emissions.expand(len(seqs), -1, -1), seqs)
    return seqs, scores


def make_crf(c=3):
    crf = CRF(c)
    with torch.no_grad():
        crf.start.normal_()
        crf.end.normal_()
        crf.transitions.normal_()
    return crf


def test_log_partition_matches_enumeration():
    crf = make_crf()
    emissions = torch.randn(1, 4, 3)
    _, scores = brute_force(crf, emissions)
    torch.testing.assert_close(crf.log_partition(emissions), torch.logsumexp(scores, 0).view(1))


def test_viterbi_matches_enumeration():
    crf = make_crf()
    for _ in range(5):
        emissions = torch.randn(1, 4, 3)
        seqs, scores = brute_force(crf, emissions)
        assert torch.equal(crf.decode(emissions)[0], seqs[scores.argmax()])


def test_probabilities_sum_to_one():
    crf = make_crf()
    emissions = torch.randn(1, 3, 3)
    seqs, _ = brute_force(crf, emissions)
    logp = crf.log_likelihood(emissions.expand(len(seqs), -1, -1), seqs)
    torch.testing.assert_close(logp.exp().sum(), torch.tensor(1.0))


def test_loss_and_gradients():
    crf = make_crf(5)
    emissions = torch.randn(4, 6, 5, requires_grad=True)
    tags = torch.randint(0, 5, (4, 6))
    loss = crf(emissions, tags)
    assert loss.item() > 0
    loss.backward()
    assert emissions.grad.abs().sum() > 0
    assert crf.transitions.grad.abs().sum() > 0


def test_batch_decode_shape():
    crf = make_crf(7)
    assert crf.decode(torch.randn(3, 9, 7)).shape == (3, 9)
