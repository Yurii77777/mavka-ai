"""Build a second witness directly from raw cells and proposed means, without gold mappings."""

import bonds
import typed


def mappings(events, checker):
    means = {}
    ids = {}
    for event in events:
        if event.get("op") != "assert" or typed.check(event):
            raise ValueError("expected valid asserted means")
        row = event["record"]
        if row["type"] != "means" or row["witness"] != checker or not row.get("card"):
            raise ValueError("expected card-specific means for the checker")
        key = row["card"], row["field"]
        if key in means:
            raise ValueError("ambiguous field mapping")
        means[key] = ((row["concept"], checker, row["stage"]),)
        ids[key] = event["id"]
    if not means:
        raise ValueError("no mappings")
    return means, ids


def evidence(events, proposals, checker, subjects, kinds):
    means, ids = mappings(proposals, checker)
    origin_by_id = {}

    def fields():
        for event in events:
            if event.get("op") != "assert":
                raise ValueError("fields must be an assert-only snapshot")
            row = event["record"]
            if row["type"] != "field" or row["thing"] not in subjects:
                continue
            key = row["card"], row["field"]
            if key not in means or means[key][0][0] not in kinds:
                continue
            fid = event["id"]
            if fid in origin_by_id or typed.check(event):
                raise ValueError(f"invalid or duplicate cell {fid}")
            origin_by_id[fid] = event["origin"], ids[key]
            yield fid, event["origin"]["source"], row["thing"], *key, row["values"]

    for eid, (origin, claim) in bonds.draw(fields(), means, kinds, set(), {checker}).items():
        if "thing" not in claim["value"]:
            continue
        source, meaning = origin_by_id[origin["at"]]
        yield dict(subject=claim["thing"], predicate=claim["concept"], value=claim["value"]["thing"],
                   literal=None, sign=1, witness=checker, event=eid, origin=origin,
                   cell_origin=source, meaning=meaning)
