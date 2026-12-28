# Entry (validated).
"""Exact minimum set cover, one answer per instance.

Method: remove dominated subsets, take essential subsets and drop
dominated elements, relabel elements so the rarest come first, then
iterative deepening on the cover size from a packing lower bound to
a greedy upper bound.  The decision search branches on the first
uncovered element (a rare one after relabelling), prunes with a
packing bound (elements no two of which share a subset each need
their own subset) and memoises uncovered sets already proved
uncoverable with a given number of subsets.
"""
import os
import sys

sys.setrecursionlimit(10000)


def solve_one(universe_size, subsets):
    full = (1 << universe_size) - 1
    masks = list({mask & full for mask in subsets if mask & full})
    union = 0
    for mask in masks:
        union |= mask
    if union != full:
        return -1
    if not full:
        return 0
    # Keep only maximal subsets: a subset of another is never needed.
    masks.sort(key=lambda mask: -mask.bit_count())
    kept = []
    for mask in masks:
        if not any(mask | other == other for other in kept):
            kept.append(mask)
    masks = kept

    def build(uncovered):
        candidates = [[] for _ in range(universe_size)]
        for mask in masks:
            rest = mask & uncovered
            while rest:
                bit = rest & -rest
                candidates[bit.bit_length() - 1].append(mask)
                rest ^= bit
        conflict = [0] * universe_size
        for element in range(universe_size):
            merged = 0
            for mask in candidates[element]:
                merged |= mask
            conflict[element] = merged
        return candidates, conflict

    uncovered = full
    taken = 0
    while True:
        candidates, conflict = build(uncovered)
        essential = None
        for element in range(universe_size):
            if uncovered >> element & 1 and len(candidates[element]) == 1:
                essential = candidates[element][0]
                break
        if essential is not None:
            uncovered &= ~essential
            taken += 1
            if not uncovered:
                return taken
            continue
        # An element is dominated when every subset covering some other
        # uncovered element also covers it: covering that element
        # covers it too, so it can be dropped from the universe.
        candidate_sets = [set(candidates[e]) for e in range(universe_size)]
        dominated = None
        for element in range(universe_size):
            if not uncovered >> element & 1:
                continue
            for other in range(universe_size):
                if (other != element and uncovered >> other & 1
                        and candidate_sets[other] <= candidate_sets[element]):
                    dominated = element
                    break
            if dominated is not None:
                break
        if dominated is None:
            break
        uncovered &= ~(1 << dominated)
        if not uncovered:
            return taken

    # Relabel the remaining elements, rarest first, and compress the
    # masks to those elements.  Branching on the lowest uncovered
    # element then branches on a rare element, and the packing bound
    # below picks rare elements first.
    candidates, conflict = build(uncovered)
    elements = [e for e in range(universe_size) if uncovered >> e & 1]
    elements.sort(key=lambda e: (len(candidates[e]),
                                 (conflict[e] & uncovered).bit_count()))
    new_position = {e: i for i, e in enumerate(elements)}
    size = len(elements)
    relabelled = []
    for mask in masks:
        new_mask = 0
        rest = mask & uncovered
        while rest:
            bit = rest & -rest
            new_mask |= 1 << new_position[bit.bit_length() - 1]
            rest ^= bit
        if new_mask:
            relabelled.append(new_mask)
    masks = list(set(relabelled))
    uncovered = (1 << size) - 1

    candidates = [[] for _ in range(size)]
    for mask in masks:
        rest = mask
        while rest:
            bit = rest & -rest
            candidates[bit.bit_length() - 1].append(mask)
            rest ^= bit
    conflict = [0] * size
    for element in range(size):
        merged = 0
        for mask in candidates[element]:
            merged |= mask
        conflict[element] = merged
    for element in range(size):
        candidates[element].sort(key=lambda mask: -mask.bit_count())
    max_size = max(mask.bit_count() for mask in masks)

    def packing_bound(rest):
        count = 0
        while rest:
            bit = rest & -rest
            count += 1
            rest &= ~conflict[bit.bit_length() - 1]
        return count

    # Greedy upper bound.
    rest = uncovered
    upper = 0
    while rest:
        best = max(masks, key=lambda mask: (mask & rest).bit_count())
        rest &= ~best
        upper += 1
    lower = max(-(-uncovered.bit_count() // max_size),
                packing_bound(uncovered))
    if lower >= upper:
        return taken + upper

    failed = {}
    failed_get = failed.get

    def search(rest, remaining):
        if not rest:
            return True
        if remaining == 0:
            return False
        if failed_get(rest, -1) >= remaining:
            return False
        if packing_bound(rest) > remaining:
            failed[rest] = remaining
            return False
        if rest.bit_count() > remaining * max_size:
            failed[rest] = remaining
            return False
        element = (rest & -rest).bit_length() - 1
        for mask in candidates[element]:
            if search(rest & ~mask, remaining - 1):
                return True
        if failed_get(rest, -1) < remaining:
            failed[rest] = remaining
        return False

    for cover_size in range(lower, upper):
        if search(uncovered, cover_size):
            return taken + cover_size
    return taken + upper


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    input_name = next(name for name in os.listdir(input_dir)
                      if name.endswith(".in"))
    with open(os.path.join(input_dir, input_name), "rb") as handle:
        numbers = list(map(int, handle.read().split()))
    iterator = iter(numbers)
    count = next(iterator, 0)
    answers = []
    for _ in range(count):
        universe_size = next(iterator)
        subset_count = next(iterator)
        subsets = []
        for _ in range(subset_count):
            element_count = next(iterator)
            mask = 0
            for _ in range(element_count):
                mask |= 1 << next(iterator)
            subsets.append(mask)
        answers.append(str(solve_one(universe_size, subsets)))
    os.makedirs(output_dir, exist_ok=True)
    output_name = input_name[:-3] + ".out"
    with open(os.path.join(output_dir, output_name), "w") as handle:
        handle.write("\n".join(answers) + ("\n" if answers else ""))


if __name__ == "__main__":
    main()
