from __future__ import annotations

from collections import Counter

from kugiri.data.splits import (
    assign_splits,
    build_groups,
    group_stats,
    normalise,
    parse_songname,
    song_key,
)


def row(kid, name="JPN - X - OP - Song", series=(), singers=(), parents=()):
    return {"kid": kid, "songname": name, "series": list(series), "singers": list(singers), "parents": list(parents)}


def test_normalise_and_songname_parsing():
    assert normalise("Kyôshoku Sôkô!") == "kyoshokusoko"
    p = parse_songname("JPN - JoJo no Kimyô na Bôken (2012) - AUDIO - JoJo ~Sono Chi no Sadame~ ~ Full Vers")
    assert p["title"] == "JoJo ~Sono Chi no Sadame~" and p["version_text"] == "Full Vers"
    assert p["head"] == "JoJo no Kimyô na Bôken (2012) - AUDIO"
    p = parse_songname("JPN - Alstroemeria Records - MV - Bad Apple!! ~ Cover Short Vers")
    assert p["title"] == "Bad Apple!!" and p["version_text"] == "Cover Short Vers"
    assert song_key("JPN - A - OP - Title - With Dash") == normalise("Title - With Dash")
    assert song_key("JPN - A - OP - Brightdown") == "brightdown"


def test_groups_parent_title_singer_series():
    rows = [
        row("a1", "JPN - S1 - OP - Alpha", parents=["pX"]),      # siblings via external parent
        row("a2", "JPN - S9 - AUDIO - Alpha Remake", parents=["pX"]),
        row("b1", "JPN - S2 - OP - Beta", singers=["s1"]),        # same title + shared singer
        row("b2", "JPN - S3 - AUDIO - Beta ~ Full Vers", singers=["s1", "s2"]),
        row("c1", "JPN - S4 - OP - Gamma", singers=["s1"]),       # same singer, other title: separate
        row("d1", "JPN - S5 - OP - Delta", series=["fr"]),        # same series
        row("d2", "JPN - S6 - OP - Epsilon", series=["fr"]),
        row("e1", "JPN - S7 - OP - Zeta", parents=["b1"]),        # parent link to catalogue kara
    ]
    g = build_groups(rows)
    assert g["a1"] == g["a2"]
    assert g["b1"] == g["b2"] == g["e1"]
    assert g["c1"] not in (g["b1"], g["a1"], g["d1"])
    assert g["d1"] == g["d2"]
    assert len(set(g.values())) == 4
    assert g["a2"] == min("a1", "a2")  # group id = smallest kid


def test_series_merge_is_size_capped():
    rows = [row(f"k{i:03d}", f"JPN - S - OP - Song{i}", series=["big"]) for i in range(10)]
    g = build_groups(rows, max_group=4)
    sizes = sorted(Counter(g.values()).values())
    assert max(sizes) <= 4 and sum(sizes) == 10
    assert group_stats(g)["n_groups"] == len(sizes)
    # without a cap everything is one franchise group
    assert len(set(build_groups(rows, max_group=100).values())) == 1


def test_generic_title_keys_do_not_chain():
    # 40 different karas called "Opening" sharing one singer: ignored (> max_key_members)
    rows = [row(f"k{i:03d}", f"JPN - S{i} - OP - Opening", singers=["s"]) for i in range(40)]
    assert len(set(build_groups(rows, max_key_members=30).values())) == 40


def make_rows(n=400):
    rows = []
    for i in range(n):
        parents = [f"k{i - 1:04d}"] if i % 4 == 1 else []  # groups of 2 (k0001 -> k0000...)
        rows.append(row(f"k{i:04d}", f"JPN - S{i} - OP - Song{i}", parents=parents))
    return rows


def test_assign_splits_sizes_determinism_and_group_integrity():
    rows = make_rows()
    usable = {r["kid"]: True for r in rows}
    usable["k0100"] = False  # its group (k0100's pair? only if linked) must stay out of eval
    groups = build_groups(rows)
    a = assign_splits(rows, usable, n_test=30, n_val=20, seed=1, groups=groups)
    b = assign_splits(rows, usable, n_test=30, n_val=20, seed=1, groups=groups)
    c = assign_splits(rows, usable, n_test=30, n_val=20, seed=2, groups=groups)
    assert a == b and a != c
    cnt = Counter(r["split"] for r in a)
    assert cnt["test"] == 30 and cnt["val"] == 20 and cnt["train"] == 350
    split_of = {r["kid"]: r["split"] for r in a}
    per_group = {}
    for r in a:
        per_group.setdefault(r["group"], set()).add(r["split"])
    assert all(len(s) == 1 for s in per_group.values())  # group never split
    assert split_of["k0100"] == "train"
    assert all(r["usable"] for r in a if r["split"] != "train")


def test_assign_splits_excludes_big_groups_and_unusable_members():
    rows = [row(f"b{i:02d}", f"JPN - S - OP - Big{i}", series=["fr"]) for i in range(30)]  # one group of 30
    rows += [row(f"u{i}", f"JPN - T{i} - OP - Solo{i}") for i in range(10)]
    usable = {r["kid"]: True for r in rows}
    out = assign_splits(rows, usable, n_test=5, n_val=3, seed=0, max_eval_group=25)
    sp = {r["kid"]: r["split"] for r in out}
    assert all(sp[f"b{i:02d}"] == "train" for i in range(30))
    assert Counter(sp.values())["test"] == 5 and Counter(sp.values())["val"] == 3


def test_priority_groups_are_drawn_first():
    rows = [row(f"k{i:03d}", f"JPN - S{i} - OP - Song{i}") for i in range(100)]
    usable = {r["kid"]: True for r in rows}
    prio = {f"k{i:03d}" for i in range(90, 100)}
    out = assign_splits(rows, usable, n_test=20, n_val=0, seed=0, priority_kids=prio, pair_frac=0.5)
    test = {r["kid"] for r in out if r["split"] == "test"}
    assert len(test) == 20 and len(test & prio) == 10


def test_pilot_only_kids():
    rows = make_rows()
    usable = {r["kid"]: True for r in rows}
    pilot = {r["kid"] for r in rows[:60]}
    out = assign_splits(rows, usable, 6, 6, seed=0, only_kids=pilot, pair_frac=0.0)
    assert {r["kid"] for r in out} == pilot
    assert Counter(r["split"] for r in out)["test"] == 6
