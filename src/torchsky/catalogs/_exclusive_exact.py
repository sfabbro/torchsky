"""Exact marginals of the one-to-one (exclusive) association, group by group.

The model is that of :mod:`._exclusive`: each primary chooses one of its
hypotheses, and no two primaries may choose hypotheses that share a source.
Primaries that share candidate sources, directly or through others, form a
*group*; groups are independent of each other. In a group the marginals are

``P(i chooses h) ~ W_h Z_i(S_h)``

where ``S_h`` is the set of contested sources of ``h`` (those that another
primary could also take) and ``Z_i(S)`` the total weight of the choices of the
group's other primaries that leave ``S`` free. Belief propagation approximates
``Z_i(S)`` by a product over ``S``, which is exact only without cycles. Two
primaries that share two candidates already make a cycle, and with several
secondary catalogues the approximation counts the competition for one object
once per catalogue.

Here ``Z_i`` is summed exactly by transfer matrices: the primaries of a group
are taken one after the other, and the state is the set of sources in use that
a later primary could still take. A forward and a backward pass over the states
give every ``Z_i``. The cost grows with the number of such sets, which is small
unless many primaries compete for the same sources; a group beyond
``max_edges`` transitions per primary is left to belief propagation.

All groups advance together, one primary per step, in segment operations.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from ._exclusive import _segment_lse
from ._pairs import connected_components

_F64 = torch.float64

#: Contested sources of a group are bits of an int64.
_MAX_BITS = 62
#: Transitions per primary, and in all, of a group before it is left to belief
#: propagation. The second bounds the memory of one group (24 bytes each).
MAX_EDGES = 1 << 18
_MAX_GROUP_EDGES = 1 << 23
#: Most groups need few transitions: they are tried with this limit first, many
#: groups at a time, and only the others go on to ``MAX_EDGES``.
_FIRST_EDGES = 1 << 11
#: Transitions of the groups solved together (bounds the memory of a batch).
_BATCH_EDGES = 1 << 22
#: Hypotheses this much less probable than "no contested source" are left out.
#: Their posterior is below it, as is their effect on every other posterior.
_LOG_NEGLIGIBLE = math.log(1e-15)


def exact_log_rho(
    owner: Tensor,
    log_weight: Tensor,
    hyp_source: Tensor,
    n_owner: int,
    *,
    max_edges: int = MAX_EDGES,
) -> tuple[Tensor, Tensor]:
    """``(log_rho [H], solved [n_owner])`` of the exclusive model.

    ``owner [H]`` is the primary of each hypothesis and ``hyp_source [H, C]``
    its sources (ids unique over the catalogues, ``-1`` for none). The
    posterior of hypothesis ``h`` within its primary is proportional to
    ``exp(log_weight + log_rho)``; ``log_rho <= 0``, and 0 for a hypothesis
    without contested sources. ``solved`` is false for the primaries of groups
    beyond ``max_edges``: their ``log_rho`` is 0 and must come from
    :func:`._exclusive.exclusive_log_rho`. A primary needs a hypothesis
    without contested sources ("no counterpart") to be solved.
    """
    dev = log_weight.device
    n_hyp = int(owner.numel())
    log_rho = torch.zeros(n_hyp, dtype=_F64, device=dev)
    solved = torch.ones(n_owner, dtype=torch.bool, device=dev)
    present = hyp_source >= 0
    if not bool(present.any()):
        return log_rho, solved
    n_src = int(hyp_source.max()) + 1
    # Candidate edges (primary, source), and the sources two primaries share.
    keys = torch.unique((owner[:, None] * n_src + hyp_source)[present])
    e_own = torch.div(keys, n_src, rounding_mode="floor")
    e_src = keys - e_own * n_src
    contested = torch.bincount(e_src, minlength=n_src) >= 2
    shared = contested[e_src]
    e_own, e_src = e_own[shared], e_src[shared]
    if e_own.numel() == 0:
        return log_rho, solved
    layout = _Groups(e_own, e_src, n_owner, n_src)
    solved[e_own[~layout.fits[e_own]]] = False

    # Hypotheses that take the same contested sources compete alike: one class.
    h = torch.nonzero(layout.fits[owner], as_tuple=True)[0]
    hyp_mask = torch.where(
        present[h] & contested[hyp_source[h].clamp_min(0)],
        layout.src_bit[hyp_source[h].clamp_min(0)],
        torch.zeros_like(hyp_source[h]),
    ).sum(-1)
    pos = layout.position[owner[h]]
    order = torch.argsort(hyp_mask, stable=True)
    order = order[torch.argsort(pos[order], stable=True)]
    pos_s, mask_s = pos[order], hyp_mask[order]
    new = torch.ones(order.numel(), dtype=torch.bool, device=dev)
    new[1:] = (pos_s[1:] != pos_s[:-1]) | (mask_s[1:] != mask_s[:-1])
    cls_s = torch.cumsum(new, 0) - 1
    hyp_cls = torch.empty_like(cls_s).index_copy_(0, order, cls_s)
    cls_pos, cls_mask = pos_s[new], mask_s[new]
    n_cls = int(cls_pos.numel())
    cls_logw = _segment_lse(log_weight[h].to(_F64), hyp_cls, n_cls)

    # Class 0 of each primary takes no contested source, if it has such a one.
    n_pos = int(layout.group.numel())
    first = torch.searchsorted(cls_pos, torch.arange(n_pos, device=dev))
    has_empty = cls_mask[first] == 0
    empty_logw = torch.where(has_empty, cls_logw[first], -math.inf)
    n_group = int(layout.size.numel())
    failed = torch.zeros(n_group, dtype=torch.bool, device=dev)
    failed[layout.group[~torch.isfinite(empty_logw)]] = True
    keep = cls_logw.detach() > empty_logw.detach()[cls_pos] + _LOG_NEGLIGIBLE
    keep &= ~failed[layout.group[cls_pos]]
    kept = torch.nonzero(keep, as_tuple=True)[0]
    count = torch.bincount(cls_pos[kept], minlength=n_pos)
    start = torch.cumsum(count, 0) - count

    kept_mask, kept_logw = cls_mask[kept], cls_logw[kept]
    kept_group = layout.group[cls_pos[kept]]
    # Logarithm of the most states a group can have: every choice compatible.
    bound = torch.zeros(n_group, dtype=_F64, device=dev).index_add(
        0, layout.group, torch.log(count.clamp_min(1).to(_F64))
    )
    # Groups of like size together, in batches of bounded memory.
    todo = torch.nonzero(~failed, as_tuple=True)[0]
    todo = todo[torch.argsort(layout.size[todo], stable=True)]
    found, values = [], []
    for limit in sorted({min(_FIRST_EDGES, max_edges), max_edges}):
        cost = torch.exp(bound[todo].clamp(max=math.log(limit))) * layout.size[todo]
        batch = torch.div(torch.cumsum(cost, 0), _BATCH_EDGES, rounding_mode="floor")
        parts = torch.unique_consecutive(batch, return_counts=True)[1].tolist()
        failed[todo] = True
        for groups in torch.split(todo, parts):
            cls, value, bad = _transfer(
                groups, layout, count, start, kept_mask, kept_logw, limit
            )
            failed[groups] = bad
            good = ~failed[kept_group[cls]]
            found.append(kept[cls[good]])
            values.append(value[good])
        todo = todo[failed[todo]]
        if todo.numel() == 0:
            break
    rest = torch.zeros(n_cls, dtype=_F64, device=dev)
    if found:
        rest = rest.index_put((torch.cat(found),), torch.cat(values))
    ok = ~failed[layout.group[cls_pos]]
    free = rest[first][cls_pos]
    cls_rho = torch.where(keep & ok, (rest - free).clamp(max=0.0), 0.0)
    log_rho = log_rho.index_put((h,), cls_rho[hyp_cls])
    solved[layout.owner[failed[layout.group]]] = False
    return log_rho, solved


class _Groups:
    """Groups of primaries that share sources, and the order they are taken in.

    Primaries are numbered by ``position``: group after group, and within a
    group by their distance from its first primary, so that few sources are in
    use at a time. ``src_bit`` is the bit of each contested source within its
    group; ``last`` the step at which its last candidate primary is taken.
    ``fits`` marks the primaries whose group has at most ``_MAX_BITS`` sources.
    """

    def __init__(self, e_own: Tensor, e_src: Tensor, n_owner: int, n_src: int):
        dev = e_own.device
        root = connected_components(n_owner + n_src, e_own, e_src + n_owner)
        src = torch.unique(e_src)
        src_root = root[src + n_owner]
        per_root = torch.bincount(src_root, minlength=n_owner)
        self.fits = torch.zeros(n_owner, dtype=torch.bool, device=dev)
        self.fits[e_own] = per_root[root[e_own]] <= _MAX_BITS
        inside = self.fits[e_own]
        e_own, e_src = e_own[inside], e_src[inside]
        own = torch.unique(e_own)
        roots, own_group = torch.unique(root[own], return_inverse=True)
        n_group = int(roots.numel())

        far = n_owner + n_src
        level = torch.full((n_owner,), far, dtype=torch.int64, device=dev)
        level[roots] = 0
        s_level = torch.full((n_src,), far, dtype=torch.int64, device=dev)
        while bool((level[own] == far).any()):
            s_level = s_level.scatter_reduce(0, e_src, level[e_own], "amin")
            level = level.scatter_reduce(0, e_own, s_level[e_src] + 1, "amin")
        order = torch.argsort(level[own], stable=True)
        order = order[torch.argsort(own_group[order], stable=True)]
        #: Primary at each position, and its group.
        self.owner, self.group = own[order], own_group[order]
        self.size = torch.bincount(self.group, minlength=n_group)
        self.first = torch.cumsum(self.size, 0) - self.size
        self.position = torch.full((n_owner,), -1, dtype=torch.int64, device=dev)
        self.position[self.owner] = torch.arange(own.numel(), device=dev)

        #: Contested sources of these groups, by group.
        src = torch.unique(e_src)
        of_group = torch.zeros(n_src, dtype=torch.int64, device=dev)
        of_group[e_src] = self.group[self.position[e_own]]
        src = src[torch.argsort(of_group[src], stable=True)]
        src_group = of_group[src]
        self.src_count = torch.bincount(src_group, minlength=n_group)
        self.src_first = torch.cumsum(self.src_count, 0) - self.src_count
        rank = torch.arange(src.numel(), device=dev) - self.src_first[src_group]
        self.src_bit = torch.zeros(n_src, dtype=torch.int64, device=dev)
        self.src_bit[src] = torch.ones_like(rank) << rank
        step = self.position[e_own] - self.first[self.group[self.position[e_own]]]
        last = torch.zeros(n_src, dtype=torch.int64, device=dev)
        self.last = last.scatter_reduce(0, e_src, step, "amax")[src]
        self.bit = self.src_bit[src]


def _transfer(
    groups: Tensor,
    layout: _Groups,
    count: Tensor,
    start: Tensor,
    cls_mask: Tensor,
    cls_logw: Tensor,
    max_edges: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """``(class, log Z_i(S_class), failed)`` of ``groups``.

    ``count``/``start`` give the classes of each position; ``failed`` marks the
    groups with too many transitions, whose values are not valid.
    """
    dev = cls_logw.device
    n_group = int(groups.numel())
    size, first = layout.size[groups], layout.first[groups]
    n_step = int(size.max())
    # The contested sources of these groups, by the step after which no primary
    # can take them.
    n_src = layout.src_count[groups]
    src_group = torch.repeat_interleave(n_src)
    src = layout.src_first[groups][src_group] + (
        torch.arange(src_group.numel(), device=dev)
        - (torch.cumsum(n_src, 0) - n_src)[src_group]
    )
    by_step = torch.argsort(layout.last[src], stable=True)
    src, src_group = src[by_step], src_group[by_step]
    n_ends = torch.bincount(layout.last[src], minlength=n_step).tolist()
    ends_group = torch.split(src_group, n_ends)
    ends_bit = torch.split(layout.bit[src], n_ends)
    alive = torch.zeros(n_group, dtype=torch.int64, device=dev)
    alive.index_add_(0, src_group, layout.bit[src])

    failed = torch.zeros(n_group, dtype=torch.bool, device=dev)
    spent = torch.zeros(n_group, dtype=torch.int64, device=dev)
    s_group = torch.arange(n_group, device=dev)
    s_mask = torch.zeros_like(s_group)
    alpha = torch.zeros(n_group, dtype=_F64, device=dev)
    steps: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]] = []
    for t in range(n_step):
        alive.index_add_(0, ends_group[t], -ends_bit[t])
        # Every state of the groups with a primary left, times its classes.
        more = (size[s_group] > t) & ~failed[s_group]
        position = first[s_group] + t
        fan = torch.where(more, count[position.clamp(max=count.numel() - 1)], 0)
        edges = torch.zeros(n_group, dtype=torch.int64, device=dev).index_add(
            0, s_group, fan
        )
        spent += edges
        failed |= (edges > max_edges) | (spent > _MAX_GROUP_EDGES)
        fan = torch.where(failed[s_group], 0, fan)
        e_in = torch.repeat_interleave(fan)
        if e_in.numel() == 0:
            break
        e_cls = start[position[e_in]] + (
            torch.arange(e_in.numel(), device=dev) - (torch.cumsum(fan, 0) - fan)[e_in]
        )
        free = (s_mask[e_in] & cls_mask[e_cls]) == 0
        e_in, e_cls = e_in[free], e_cls[free]
        out_group = s_group[e_in]
        out_mask = (s_mask[e_in] | cls_mask[e_cls]) & alive[out_group]
        order = torch.argsort(out_mask, stable=True)
        order = order[torch.argsort(out_group[order], stable=True)]
        g_s, m_s = out_group[order], out_mask[order]
        new = torch.ones(order.numel(), dtype=torch.bool, device=dev)
        new[1:] = (g_s[1:] != g_s[:-1]) | (m_s[1:] != m_s[:-1])
        out_s = torch.cumsum(new, 0) - 1
        e_out = torch.empty_like(out_s).index_copy_(0, order, out_s)
        steps.append((alpha, fan > 0, e_in, e_cls, e_out))
        s_group, s_mask = g_s[new], m_s[new]
        alpha = _segment_lse(alpha[e_in] + cls_logw[e_cls], e_out, s_group.numel())
    if not steps:
        return groups[:0], alpha[:0], failed
    beta = torch.zeros(alpha.numel(), dtype=_F64, device=dev)
    found, values = [], []
    for alpha_in, taken, e_in, e_cls, e_out in reversed(steps):
        after = beta[e_out]
        found.append(e_cls)
        values.append(alpha_in[e_in] + after)
        total = _segment_lse(cls_logw[e_cls] + after, e_in, alpha_in.numel())
        # A group whose last primary was taken before this step ends at weight 1.
        beta = torch.where(taken, total, 0.0)
    # Each class belongs to one primary, so to one step.
    cls, index = torch.unique(torch.cat(found), return_inverse=True)
    value = _segment_lse(torch.cat(values), index, int(cls.numel()))
    return cls, value, failed


__all__ = ["MAX_EDGES", "exact_log_rho"]
