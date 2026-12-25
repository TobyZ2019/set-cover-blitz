import sys
sys.setrecursionlimit(10000)


def _popcount(x):
    return x.bit_count()


def _prune_dominated(masks):
    """Drop duplicates and any set that is a subset of another set."""
    masks = list(dict.fromkeys(m for m in masks if m))
    masks.sort(key=_popcount, reverse=True)
    kept = []
    for m in masks:
        for k in kept:
            if m & ~k == 0:  # m subset of k
                break
        else:
            kept.append(m)
    return kept


def _components(full, masks):
    """Split into independent components (no set crosses components)."""
    # conflict[e] = union of sets containing e
    elems = []
    x = full
    while x:
        b = x & -x
        elems.append(b)
        x ^= b
    conflict = {}
    for b in elems:
        c = 0
        for m in masks:
            if m & b:
                c |= m
        conflict[b] = c & full
    comps = []
    remaining = full
    while remaining:
        seed = remaining & -remaining
        comp = 0
        stack = [seed]
        seen = seed
        while stack:
            b = stack.pop()
            comp |= b
            nb = conflict[b] & remaining & ~seen
            while nb:
                bit = nb & -nb
                nb ^= bit
                seen |= bit
                stack.append(bit)
        comps.append(comp)
        remaining &= ~comp
    return comps


def _greedy(full, masks):
    uncovered = full
    chosen = []
    while uncovered:
        best = 0
        best_gain = 0
        for m in masks:
            gain = _popcount(m & uncovered)
            if gain > best_gain:
                best_gain = gain
                best = m
        if best_gain == 0:
            return None
        chosen.append(best)
        uncovered &= ~best
    # Drop redundant sets (reverse order tends to keep early, large sets).
    i = len(chosen) - 1
    while i >= 0:
        rest = 0
        for j, m in enumerate(chosen):
            if j != i:
                rest |= m
        if rest & full == full:
            chosen.pop(i)
        i -= 1
    return len(chosen)


def _solve_component(full, masks):
    masks = _prune_dominated([m & full for m in masks])
    union = 0
    for m in masks:
        union |= m
    if union & full != full:
        return -1
    if full == 0:
        return 0

    comps = _components(full, masks)
    if len(comps) > 1:
        total = 0
        for comp in comps:
            sub = [m for m in masks if m & comp]
            r = _solve_component(comp, sub)
            if r < 0:
                return -1
            total += r
        return total

    ub = _greedy(full, masks)
    if ub is None:
        return -1
    if ub <= 1:
        return ub

    # Element -> covering set indices, rarest elements first.
    elems = []
    x = full
    while x:
        b = x & -x
        elems.append(b)
        x ^= b
    coverers = {}
    conflict = {}
    for b in elems:
        lst = [m for m in masks if m & b]
        coverers[b] = lst
        c = 0
        for m in lst:
            c |= m
        conflict[b] = c
    elems.sort(key=lambda b: len(coverers[b]))

    def packing_lb(uncovered, order=None):
        # Greedily pick elements no single set can cover two of;
        # each picked element forces a distinct set.
        forbidden = 0
        count = 0
        for b in (elems if order is None else order):
            if uncovered & b and not (forbidden & b):
                count += 1
                forbidden |= conflict[b]
        return count

    # A few orderings at the root often raise the packing bound.
    lb = packing_lb(full)
    orders = [elems[::-1], sorted(elems), sorted(elems, reverse=True)]
    state = 0x9E3779B97F4A7C15 ^ full ^ len(masks)
    for _ in range(16):
        order = elems[:]
        for i in range(len(order) - 1, 0, -1):
            state ^= (state << 13) & 0xFFFFFFFFFFFFFFFF
            state ^= state >> 7
            state ^= (state << 17) & 0xFFFFFFFFFFFFFFFF
            j = state % (i + 1)
            order[i], order[j] = order[j], order[i]
        orders.append(order)
    for order in orders:
        v = packing_lb(full, order)
        if v > lb:
            lb = v
    max_cov = max(_popcount(m) for m in masks)
    ceil_lb = -(-_popcount(full) // max_cov)
    if ceil_lb > lb:
        lb = ceil_lb
    if lb >= ub:
        return ub

    failed = {}

    def can(uncovered, k):
        if uncovered == 0:
            return True
        if k <= 0:
            return False
        if k == 1:
            for m in masks:
                if uncovered & ~m == 0:
                    return True
            return False
        if failed.get(uncovered, -1) >= k:
            return False
        # Lower bounds.
        if packing_lb(uncovered) > k:
            failed[uncovered] = max(k, failed.get(uncovered, -1))
            return False
        # Branch on the uncovered element with fewest covering sets.
        best_opts = None
        for b in elems:
            if not (uncovered & b):
                continue
            opts = [m for m in coverers[b] if m & uncovered]
            if not opts:
                failed[uncovered] = max(k, failed.get(uncovered, -1))
                return False
            if best_opts is None or len(opts) < len(best_opts):
                best_opts = opts
                if len(opts) == 1:
                    break
        # Largest coverage first; drop options dominated w.r.t. uncovered.
        scored = sorted(
            ((_popcount(m & uncovered), m) for m in best_opts),
            reverse=True,
        )
        tried = []
        for _, m in scored:
            cov = m & uncovered
            dominated = False
            for t in tried:
                if cov & ~t == 0:
                    dominated = True
                    break
            if dominated:
                continue
            tried.append(cov)
            if can(uncovered & ~m, k - 1):
                return True
        failed[uncovered] = max(k, failed.get(uncovered, -1))
        return False

    for k in range(lb, ub):
        if can(full, k):
            return k
    return ub


def solve_case(u, masks):
    if u == 0:
        return 0
    full = (1 << u) - 1
    return _solve_component(full, masks)


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    t = data[0]
    pos = 1
    out = []
    for _ in range(t):
        if pos >= len(data):
            break
        u = data[pos]
        m = data[pos + 1]
        pos += 2
        masks = []
        for _ in range(m):
            k = data[pos]
            pos += 1
            mask = 0
            for e in data[pos:pos + k]:
                if 0 <= e < u:
                    mask |= 1 << e
            pos += k
            masks.append(mask)
        out.append(str(solve_case(u, masks)))
    sys.stdout.write("\n".join(out))
    if out:
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
