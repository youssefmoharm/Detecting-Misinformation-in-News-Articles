import pandas as pd

from misinfo import data


def test_strips_wire_dateline_and_outlet_suffix():
    title, text = data.strip_source_markers(
        "Senate passes bill - The New York Times",
        "WASHINGTON (Reuters) - The Senate passed the bill on Friday.",
    )
    assert title == "Senate passes bill"
    assert text == "The Senate passed the bill on Friday."
    assert "Reuters" not in text


def test_strips_multiword_dateline_and_photo_credit():
    _, text = data.strip_source_markers(
        "", "NEW YORK/LONDON (Reuters) - Shares rose.\nFeatured image via Getty Images\nMore."
    )
    assert text.startswith("Shares rose.")
    assert "Featured image" not in text


def test_leaves_normal_text_alone():
    title, text = data.strip_source_markers("A title", "Reuters reported that prices rose.")
    assert title == "A title"
    assert text == "Reuters reported that prices rose."


def _frame(n):
    body = "word " * 30
    rows = [{"title": f"t{i}", "text": f"{body} unique {i}", "label": i % 2} for i in range(n)]
    return pd.DataFrame(rows)


def test_clean_drops_duplicates_short_and_conflicts():
    df = _frame(10)
    df = pd.concat([df, df.iloc[[0]]])                                       # exact duplicate
    df.loc[len(df)] = {"title": "x", "text": "too short", "label": 1}         # short body
    clash = df.iloc[1].to_dict(); clash["label"] = 1 - clash["label"]; clash["title"] = "other"
    df.loc[len(df) + 1] = clash                                               # same body, other label
    out = data.clean(df.reset_index(drop=True))
    assert out["text"].is_unique
    assert (out["text"].str.split().str.len() >= 20).all()
    assert len(out) == 9
    assert set(out.columns) == {"title", "text", "content", "label"}


def test_split_is_deterministic_and_disjoint():
    df = data.clean(_frame(200))
    a, b = data.split(df), data.split(df)
    assert a.test["content"].tolist() == b.test["content"].tolist()
    sets = [set(x["content"]) for x in (a.train, a.val, a.test)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert len(a.train) == 140 and len(a.val) == 30 and len(a.test) == 30
