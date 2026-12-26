"""Exact minimum set cover, least CPU.

Method: reductions first (dominated sets, essential sets, dominated
elements, connected components), then iterative deepening from a size
lower bound: depth-first search for a cover of k sets, k = lb, lb+1, ...
Branching picks a rarest uncovered element and tries the sets covering
it, largest first, skipping options dominated with respect to the
uncovered set. A node is pruned when the uncovered elements cannot fit
in k sets of the largest size (so every chosen set must newly cover at
least pc - (k-1)*maxcov elements), and failed uncovered masks are
memoized per k. Elements are renumbered by increasing frequency so the
lowest uncovered bit is always a rarest uncovered element.

Input/output: graders mount one input file in the input directory
(MAKEFUN_INPUT_DIR, else /input) and expect the answer in the output
directory (MAKEFUN_OUTPUT_DIR, else /output) under the same stem with
a .out suffix. With no input file present, read stdin and write stdout.
"""

import os
import sys

sys.setrecursionlimit(10000)


def _solve_reduced(u, masks):
    """Optimum for a reduced instance: masks over elements 0..u-1, union
    full, no empty/duplicate/dominated sets, one component."""
    full = (1 << u) - 1
    masks.sort(key=lambda m: -m.bit_count())
    maxcov = masks[0].bit_count()
    if maxcov == u:
        return 1
    # Renumber elements by increasing frequency.
    freq = [0] * u
    for m in masks:
        x = m
        while x:
            b = x & -x
            freq[b.bit_length() - 1] += 1
            x ^= b
    order = sorted(range(u), key=freq.__getitem__)
    perm = [0] * u
    for new, old in enumerate(order):
        perm[old] = new
    renumbered = []
    for m in masks:
        nm = 0
        x = m
        while x:
            b = x & -x
            nm |= 1 << perm[b.bit_length() - 1]
            x ^= b
        renumbered.append(nm)
    masks = renumbered  # still largest first (sizes unchanged)

    # Greedy upper bound (only used as a cap / equality shortcut).
    unc = full
    ub = 0
    while unc:
        best = 0
        bg = -1
        for m in masks:
            g = (m & unc).bit_count()
            if g > bg:
                bg = g
                best = m
        unc &= ~best
        ub += 1
    # Lower bound: fewest largest sets whose sizes can reach u.
    lb = 0
    s = 0
    while s < u:
        s += masks[lb].bit_count()
        lb += 1
    if lb >= ub:
        return ub

    coverers = [[] for _ in range(u)]
    for m in masks:  # largest first, so each coverer list is too
        x = m
        while x:
            b = x & -x
            coverers[b.bit_length() - 1].append(m)
            x ^= b
    coverers = [tuple(c) for c in coverers]
    failed = [set() for _ in range(ub + 1)]

    def can2(unc):
        """Can two sets cover unc?"""
        pc = unc.bit_count()
        if pc > 2 * maxcov:
            return False
        need = pc - maxcov
        e = (unc & -unc).bit_length() - 1
        for m in coverers[e]:
            if need > 1 and (m & unc).bit_count() < need:
                continue
            rem = unc & ~m
            if not rem:
                return True
            if rem.bit_count() > maxcov:
                continue
            e2 = (rem & -rem).bit_length() - 1
            for m2 in coverers[e2]:
                if not rem & ~m2:
                    return True
        return False

    def can(unc, k):
        if not unc:
            return True
        pc = unc.bit_count()
        if pc > k * maxcov:
            return False
        if k == 1:
            for m in masks:
                if m.bit_count() < pc:
                    break
                if not unc & ~m:
                    return True
            return False
        if k == 2:
            return can2(unc)
        if unc in failed[k]:
            return False
        # Each chosen set must newly cover at least `need` elements,
        # otherwise k sets cannot reach pc elements in total.
        need = pc - (k - 1) * maxcov
        e = (unc & -unc).bit_length() - 1
        tried = []
        for m in coverers[e]:
            cov = m & unc
            if need > 1 and cov.bit_count() < need:
                continue
            dominated = False
            for t in tried:
                if not cov & ~t:
                    dominated = True
                    break
            if dominated:
                continue
            tried.append(cov)
            if can(unc & ~m, k - 1):
                return True
        failed[k].add(unc)
        return False

    for k in range(lb, ub):
        if can(full, k):
            return k
    return ub


def _drop_dominated(masks):
    """Dedupe and drop empty sets and sets contained in another set."""
    masks = list(dict.fromkeys(m for m in masks if m))
    masks.sort(key=lambda m: -m.bit_count())
    kept = []
    for m in masks:
        for k in kept:
            if not m & ~k:
                break
        else:
            kept.append(m)
    return kept


def solve_case(u, masks):
    if u == 0:
        return 0
    full = (1 << u) - 1
    masks = [m & full for m in masks]
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1

    total = 0
    stack = [(full, _drop_dominated(masks))]
    while stack:
        univ, ms = stack.pop()
        if not univ:
            continue
        # Essential sets: an element in exactly one set forces that set.
        while True:
            freq = [0] * 40
            owner = [0] * 40
            for m in ms:
                x = m
                while x:
                    b = x & -x
                    e = b.bit_length() - 1
                    freq[e] += 1
                    owner[e] = m
                    x ^= b
            forced = 0
            x = univ
            while x:
                b = x & -x
                if freq[b.bit_length() - 1] == 1:
                    forced = owner[b.bit_length() - 1]
                    break
                x ^= b
            if not forced:
                break
            total += 1
            univ &= ~forced
            if not univ:
                break
            ms = _drop_dominated([m & univ for m in ms])
        if not univ:
            continue

        elems = []
        x = univ
        while x:
            b = x & -x
            elems.append(b.bit_length() - 1)
            x ^= b

        # Dominated elements: if every set covering e also covers f,
        # covering e covers f, so f need not be covered separately.
        cov_mask = [0] * 40  # element -> bitmask of covering set indices
        for j, m in enumerate(ms):
            x = m
            while x:
                b = x & -x
                cov_mask[b.bit_length() - 1] |= 1 << j
                x ^= b
        drop = 0
        for f in elems:
            cf = cov_mask[f]
            for e in elems:
                if e != f and not cov_mask[e] & ~cf:
                    # For equal coverer sets keep only the first element.
                    if cov_mask[e] != cf or e < f:
                        drop |= 1 << f
                        break
        if drop:
            stack.append((univ & ~drop, _drop_dominated(
                [m & ~drop for m in ms])))
            continue

        # Connected components: no set crosses between components, so
        # they can be solved independently and summed.
        conflict = [0] * 40  # element -> union of sets covering it
        for m in ms:
            x = m
            while x:
                b = x & -x
                conflict[b.bit_length() - 1] |= m
                x ^= b
        comps = []
        remaining = univ
        while remaining:
            seed = remaining & -remaining
            comp = 0
            seen = seed
            todo = [seed]
            while todo:
                b = todo.pop()
                comp |= b
                nb = conflict[b.bit_length() - 1] & remaining & ~seen
                while nb:
                    bit = nb & -nb
                    nb ^= bit
                    seen |= bit
                    todo.append(bit)
            comps.append(comp)
            remaining &= ~comp
        if len(comps) > 1:
            for comp in comps:
                stack.append((comp, _drop_dominated(
                    [m & comp for m in ms if m & comp])))
            continue

        # Compact element numbering to 0..u2-1 and solve exactly.
        if univ == (1 << len(elems)) - 1:
            total += _solve_reduced(len(elems), ms)
        else:
            perm = {old: new for new, old in enumerate(elems)}
            cms = []
            for m in ms:
                nm = 0
                x = m
                while x:
                    b = x & -x
                    nm |= 1 << perm[b.bit_length() - 1]
                    x ^= b
                cms.append(nm)
            total += _solve_reduced(len(elems), cms)
    return total


def _solve_bytes(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    t = nums[0]
    pos = 1
    out = []
    for _ in range(t):
        u = nums[pos]
        m = nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(m):
            k = nums[pos]
            pos += 1
            mask = 0
            for e in nums[pos:pos + k]:
                mask |= 1 << e
            pos += k
            masks.append(mask)
        out.append(str(solve_case(u, masks)))
    return ("\n".join(out) + "\n").encode()


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
        result = _solve_bytes(data)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "wb") as fh:
            fh.write(result)
    else:
        sys.stdout.buffer.write(_solve_bytes(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
