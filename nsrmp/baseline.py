"""Purely neural baselines (paper Sec. IV-B "NMN+" comparison).

`NeuralBaseline` is the end-to-end GRU baseline; `ParsedNeuralBaseline` (below) is the parse-matched one.

It sees the same object features/boxes and uses the same Action Simulator and loss as the
neuro-symbolic model, but reads the instruction with a GRU and never builds a program.
Each object is scored on its own (feature, box, sentence), so relations between objects have to
be squeezed into the sentence vector.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from nsrmp.batch import VOCAB
from nsrmp.data import ACTIONS, ANY, FEATURE_DIM, RELATIONS
from nsrmp.execution import ActionSimulator, apply_move, execute_steps


def _scorer(hidden):
    return nn.Sequential(nn.Linear(FEATURE_DIM + 4 + hidden, 64), nn.ReLU(), nn.Linear(64, 1))


class NeuralBaseline(nn.Module):
    def __init__(self, word_dim=32, hidden=64):
        super().__init__()
        self.words = nn.Embedding(len(VOCAB), word_dim, padding_idx=0)
        self.gru = nn.GRU(word_dim, hidden, batch_first=True)
        self.subject_head, self.reference_head = _scorer(hidden), _scorer(hidden)
        self.action_head = nn.Linear(hidden, len(ACTIONS))
        self.sim = ActionSimulator()
        self.hard = False  # set by evaluate(..., hard=True)

    def encode(self, tokens, lengths):
        """tokens (M, L), lengths (M,) -> sentence vector (M, hidden) = GRU state at the last word."""
        out, _ = self.gru(self.words(tokens))
        last = (lengths - 1).clamp(min=0)
        return out[torch.arange(len(tokens)), last]

    def _attend(self, head, feats, boxes, sent, mask):
        sent = sent[:, None, :].expand(-1, feats.shape[1], -1)
        logits = head(torch.cat([feats, boxes, sent], dim=-1))[..., 0]
        return F.softmax(logits.masked_fill(mask == 0, float("-inf")), dim=-1)

    def forward(self, batch):
        B, S, L = batch.tokens.shape
        sentences = self.encode(batch.tokens.view(B * S, L), batch.lengths.view(B * S)).view(B, S, -1)
        boxes, subj_ws = batch.boxes, []
        for k in range(S):
            active = (batch.n_steps > k).float()[:, None]
            subj = self._attend(self.subject_head, batch.feats, boxes, sentences[:, k], batch.mask) * active
            ref = self._attend(self.reference_head, batch.feats, boxes, sentences[:, k], batch.mask) * active
            action_probs = F.softmax(self.action_head(sentences[:, k]), dim=-1)
            boxes = apply_move(self.sim, boxes, subj, ref, action_probs @ self.sim.action_emb.weight, self.hard)
            subj_ws.append(subj)
        return boxes, torch.stack(subj_ws, dim=1)


def _mlp(sizes):
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers += [nn.Linear(a, b)] + ([nn.ReLU()] if i < len(sizes) - 2 else [])
    return nn.Sequential(*layers)


class _ProductAttention(nn.Module):
    """One role of the authors' NMN+: two attentions over objects, multiplied and renormalised.

        att_x = softmax_i( MLP_x([Map_x(sentence); f_i]) ),  x in {a, b}
        w     = att_a * att_b / sum_i(att_a * att_b)

    No box enters the score. Widths are the authors' (Map 512-256, scorer 256-256-128-1 on
    visual_dim + 256) divided by 4 and with the feature size of our world.
    """

    def __init__(self, hidden):
        super().__init__()
        self.maps = nn.ModuleList(_mlp([hidden, 128, 64]) for _ in range(2))
        self.scorers = nn.ModuleList(_mlp([FEATURE_DIM + 64, 64, 64, 32, 1]) for _ in range(2))

    def forward(self, feats, sent, mask):
        attentions = []
        for to_attention_space, scorer in zip(self.maps, self.scorers):
            q = to_attention_space(sent)[:, None, :].expand(-1, feats.shape[1], -1)
            attentions.append(_masked_softmax(scorer(torch.cat([q, feats], dim=-1))[..., 0], mask))
        total = attentions[0] * attentions[1]
        return total / total.sum(-1, keepdim=True).clamp(min=1e-12)


class AuthorsNMNBaseline(NeuralBaseline):
    """Port of the authors' NMN+ object scoring (baselineModel.py of the NSRMP code) onto our world.

    Same GRU sentence encoder and multi-step loop as `NeuralBaseline` (inherited, only the heads
    differ). Per role (subject, reference) two attentions over objects are multiplied
    (`_ProductAttention`), computed from the sentence and the object feature only, with no box
    input. The action is softmax(decoder(sentence)), with the authors' 4 hidden layers scaled by 1/4.

    Deviation: the authors predict the new box with their own MLP `pred` on
    [action probs, reference loc, subject loc]. To keep the comparison fair we use our shared
    `ActionSimulator` and `apply_move` (action_probs @ action embeddings), as `NeuralBaseline` does.
    Supports the hard (argmax) evaluation like every model here.
    """

    def __init__(self, word_dim=32, hidden=64):
        super().__init__(word_dim, hidden)
        self.subject_head, self.reference_head = _ProductAttention(hidden), _ProductAttention(hidden)
        self.action_head = _mlp([hidden, 128, 64, 64, 32, len(ACTIONS)])

    def _attend(self, head, feats, boxes, sent, mask):
        return head(feats, sent, mask)


class Find(nn.Module):
    """Neural attention over objects for one noun phrase, given its parsed word groups.

        word score        s(i, v) = <A f_i, B v>                    (bias-free dot product)
        anchor attention  a_j = softmax_j s(j, anchor_vec)
        context box       c   = sum_j a_j box_j
        attention         w_i = softmax_i( s(i, head_vec) + has_rel * MLP([box_i; c; 10 (box_i - c); rel_vec]) )

    Why this shape (README, "Making the parse-matched baseline learn"): with no words and no
    relation every object gets the same score, so attention can only become peaked by matching
    words; a concat-MLP scorer instead collapsed onto an arbitrary object. One module is shared
    by subject, reference and anchor phrases (as in NMN, and as NSModel shares Filter), so
    grounding learned for one role transfers to the others. The scaled box difference is the same
    input NSModel's relation MLP gets.
    """

    def __init__(self, word_dim, hidden):
        super().__init__()
        self.obj, self.word = nn.Linear(FEATURE_DIM, hidden, bias=False), nn.Linear(word_dim, hidden, bias=False)
        self.relation = nn.Sequential(nn.Linear(12 + word_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def score(self, feats, words):
        return torch.einsum("bnh,bh->bn", self.obj(feats), self.word(words))

    def forward(self, head_vec, rel_vec, anchor_vec, has_rel, feats, boxes, mask):
        N = feats.shape[1]
        anchor = _masked_softmax(self.score(feats, anchor_vec), mask)
        context = torch.einsum("bn,bnk->bk", anchor, boxes)[:, None].expand(-1, N, -1)
        pair = torch.cat([boxes, context, 10 * (boxes - context), rel_vec[:, None].expand(-1, N, -1)], dim=-1)
        logits = self.score(feats, head_vec) + has_rel[:, None] * self.relation(pair)[..., 0]
        return _masked_softmax(logits, mask)


def _masked_softmax(logits, mask):
    return F.softmax(logits.masked_fill(mask == 0, float("-inf")), dim=-1)


class ParsedNeuralBaseline(nn.Module):
    """Parse-matched neural baseline (closer to the paper's NMN+, which shares the language
    encoder and splitter with the main model).

    It gets the same parse as NSModel, as word groups per step (`ROLE_GROUPS` in batch.py): the
    subject's concept words / relation word / anchor concept words, the same for the reference,
    and the action word. Each group is a bag (mean) of word embeddings from one table. There is no
    Filter/Relate/Unique execution and there are no concept embeddings: each noun phrase is found
    by neural attention (`Find`), relations by attention-pooled context.
    """

    def __init__(self, word_dim=32, hidden=64, *, sim=None):
        super().__init__()
        self.words = nn.Embedding(len(VOCAB), word_dim, padding_idx=0)
        self.find = Find(word_dim, hidden)
        self.action_head = nn.Linear(word_dim, len(ACTIONS))
        self.sim = ActionSimulator() if sim is None else sim
        self.hard = False  # set by evaluate(..., hard=True)

    @property
    def relation_module(self):
        return self.find.relation

    def bag(self, ids):
        """ids (..., L) -> mean word embedding over non-padding words (zero for an empty group)."""
        present = (ids > 0).float()[..., None]
        return (self.words(ids) * present).sum(-2) / present.sum(-2).clamp(min=1)

    def _ground_roles(self, tokens, active, feats, boxes, mask):
        g = self.bag(tokens)
        present = tokens.ne(0).any(-1)
        subj = self.find(g[:, 0], g[:, 1], g[:, 2], present[:, 1], feats, boxes, mask)
        ref = self.find(g[:, 3], g[:, 4], g[:, 5], present[:, 4], feats, boxes, mask)
        probs = F.softmax(self.action_head(g[:, 6]), dim=-1)
        return subj * active, ref * active, probs @ self.sim.action_emb.weight

    def _ground_step(self, moves, feats, boxes, mask):
        tokens = torch.tensor([_move_tokens(move) for move in moves], device=boxes.device)
        active = tokens[:, 6, :1].ne(0)
        return self._ground_roles(tokens, active, feats, boxes, mask)

    def execute(self, scene, program, *, move_mode):
        return execute_steps(scene, program, self.sim, self._ground_step, move_mode=move_mode)

    def forward(self, batch):
        boxes, subj_ws = batch.boxes, []
        for k in range(batch.role_tokens.shape[1]):
            subj, ref, action = self._ground_roles(batch.role_tokens[:, k], (batch.n_steps > k)[:, None],
                                                  batch.feats, boxes, batch.mask)
            boxes = apply_move(self.sim, boxes, subj, ref, action, self.hard)
            subj_ws.append(subj)
        return boxes, torch.stack(subj_ws, dim=1)


def _phrase_tokens(phrase):
    _, (_, (_, source, colour), shape) = phrase
    head = tuple(0 if word == ANY else VOCAB.index(word) for word in (colour, shape))
    if source[0] == "Scene":
        return head, (0, 0), (0, 0)
    _, anchor, relation = source
    return head, (VOCAB.index(relation), 0), _phrase_tokens(anchor)[0]


def _move_tokens(move):
    if move is None:
        return ((0, 0),) * 7
    _, action, subject, reference = move
    action_id = VOCAB.index(RELATIONS[ACTIONS.index(action)])
    return (*_phrase_tokens(subject), *_phrase_tokens(reference), (action_id, 0))
