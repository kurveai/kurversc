"""CatBoost link diagnostic. This is a separate ranking experiment, not a RelArena registration.
Use the official train and validation link histories only. Each forecast uses its own
previous destinations and a global popularity list computed before its timestamp.
"""

import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from kurversc.catboost_backend import CatBoost
from relbench.base import RecommendationTask
from relbench.tasks import task_registry
from setup_run import q as base
from setup_run import rows


def setup(slug):
    assert rows[slug]["protocol"] == "link diagnostic"
    ds, name = slug.split("/")
    cls, _, settings = task_registry[ds][name]
    assert issubclass(cls, RecommendationTask)
    folder = Path(settings["cache_dir"])
    if not (folder / "test.parquet").exists():
        folder = base / "splits" / slug
    assert (folder / "test.parquet").exists()
    return cls, folder, base / "links" / slug


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def predict(slug):
    start = time.monotonic()
    task, d, out = setup(slug)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "sealed.json").exists():
        return
    src, dst, ts, k = (
        task.src_entity_col,
        task.dst_entity_col,
        task.time_col,
        task.eval_k,
    )
    horizon = int(task.timedelta.total_seconds())
    keys = pd.read_parquet(d / "test.parquet", columns=[src, ts])
    assert keys[ts].nunique() == 1 and not keys[src].duplicated().any()
    cutoff = pd.Timestamp(keys[ts].iloc[0])
    top = max(32, 2 * k)
    with (
        tempfile.TemporaryDirectory(dir=out) as tmp,
        duckdb.connect(
            config={
                "threads": 2,
                "memory_limit": "2400MiB",
                "temp_directory": tmp,
                "max_temp_directory_size": "24GiB",
            }
        ) as db,
    ):
        sql = db.execute
        sql(
            f'''create table links as select "{src}"::bigint s,unnest("{dst}")::bigint d,epoch("{ts}")::bigint t
                from read_parquet(?)''',
            [[str(d / "train.parquet"), str(d / "val.parquet")]],
        )
        anchors = [
            r[0]
            for r in sql(
                "select distinct t from links order by t desc limit 3"
            ).fetchall()
        ]
        now = int(cutoff.value // 10**9)
        assert (
            len(anchors) == 3
            and now >= anchors[0] + horizon
            and all(a - b >= horizon for a, b in zip(anchors, anchors[1:]))
        )
        print("task", slug, len(keys), "K", k, anchors, flush=True)

        def build(at):
            # recency is measured in forecast horizons since the link became observable
            sql(f"""create or replace temp table past as select s,d,count(*)::integer cnt,
                   min(({at}-t)/{horizon}-1)::float delay,max(({at}-t)/{horizon}-1)::float span,
                   sum(1/(1+({at}-t)/{horizon}))::float mass from links
                   where t+{horizon}<={at} group by s,d""")
            sql("""create or replace temp table pop as select d,sum(cnt)::float volume,count(*)::float audience,
                min(delay) age,max(span) first_age,sum(mass)::float popularity,
                sum((delay<1)::int)::float fresh,sum((delay<4)::int)::float recent,
                avg(cnt)::float intensity from past group by d""")
            sql(f"""create or replace temp table pool as select d from pop
                       order by popularity desc,volume desc,d limit {top}""")
            assert sql("select count(*) from pool").fetchone()[0] >= k

        def features(batch, at, train):
            db.register("qs", batch)
            # Candidates and feature values depend on historical edges and source ID only.
            # Holdout success is never used to retrieve training negatives or test candidates.
            target = (
                f"left join (select distinct s,d,1 as hit from links where t={at}) y using (s,d)"
                if train
                else ""
            )
            label = ",coalesce(y.hit,0)::int as label" if train else ""
            df = sql(f"""with h as materialized (
                          select p.*,row_number() over (partition by s order by mass desc,delay asc,d) as pos,
                            count(*) over(partition by s)::float as degree,
                            sum(cnt) over(partition by s)::float as activity,
                            min(delay) over(partition by s) as inactivity
                          from past p semi join qs using (s)),
                        u as (select s,degree,activity,inactivity from h where pos=1),
                        pair as (select qs.s,pool.d from qs cross join pool union
                                 select s,d from h where pos<={top})
                        select q.rid,p.d,coalesce(u.degree,0) as degree,coalesce(u.activity,0) as activity,
                          u.inactivity,coalesce(h.cnt,0) as freq,h.delay,h.span,coalesce(h.mass,0) as mass,
                          coalesce(h.cnt/u.activity,0) as share,coalesce(h.mass/sqrt(pop.popularity),0) as affinity,
                          pop.volume,pop.audience,pop.age,pop.first_age,pop.popularity,pop.fresh,pop.recent,
                          pop.intensity,pop.fresh/pop.audience as fresh_fraction,pop.recent/pop.audience as recent_fraction
                          {label}
                        from pair p join qs q using(s) join pop using(d)
                        left join h using(s,d) left join u using(s) {target}
                        order by q.rid,p.d""").df()
            db.unregister("qs")
            assert df["rid"].nunique() == len(batch)
            return df

        pieces = []
        for anchor in reversed(anchors[:2]):
            build(anchor)
            cap = min(8192, 400000 // top)
            batch = sql(
                f"select distinct s from links where t={anchor} order by hash(s),s limit {cap}"
            ).df()
            batch["rid"] = np.arange(len(batch))
            pieces.append(features(batch, anchor, True).drop(columns=["rid", "d"]))
        train = pd.concat(pieces, ignore_index=True)
        y = train.pop("label")
        print("train", train.shape, int(y.sum()), flush=True)
        assert y.nunique() == 2
        opts = {"iterations": 120, "depth": 6, "learning_rate": 0.08, "l2_leaf_reg": 3}
        fitted = CatBoost(threads=2).fit_objective(
            train,
            y,
            objective="classification",
            categorical=[],
            seed=0,
            sample_weight=None,
            options=opts,
        )
        cols = train.columns.tolist()
        del pieces, train
        build(now)
        rankings = []
        step = max(500, 400000 // top)
        for a in range(0, len(keys), step):
            batch = pd.DataFrame(
                {"s": keys[src].iloc[a : a + step].to_numpy(dtype="int64")}
            )
            batch["rid"] = np.arange(len(batch))
            features_test = features(batch, now, False)
            labels = fitted.predict_proba(features_test[cols], thread_count=2)[:, 1]
            assert np.isfinite(labels).all()
            scores = features_test[["rid", "d", "popularity"]].assign(value=labels)
            ordered = scores.sort_values(
                ["rid", "value", "popularity", "d"],
                ascending=[True, False, False, True],
            )
            topk = ordered.groupby("rid", sort=False).head(k)
            assert np.array_equal(
                topk.rid.to_numpy(), np.repeat(np.arange(len(batch)), k)
            )
            rankings.append(topk.d.to_numpy().reshape(-1, k))
        ranked = np.concatenate(rankings)
        assert (
            ranked.shape == (len(keys), k)
            and (ranked >= 0).all()
            and (np.diff(np.sort(ranked, axis=1), axis=1) > 0).all()
        )
        path = out / "predictions.npz"
        np.savez_compressed(
            path, prediction=ranked, source=keys[src].to_numpy(dtype="int64")
        )
        record = dict(
            task=slug,
            profile="CatBoost prior-link ranking diagnostic",
            trained=len(y),
            positives=int(y.sum()),
            settings=opts,
            seed=0,
            k=k,
            rows=len(keys),
            seconds=time.monotonic() - start,
            sha256=sha(path),
            heldout_targets_used=False,
        )
        (out / "sealed.json").write_text(json.dumps(record, indent=2) + "\n")


def score(slug):
    cls, d, out = setup(slug)
    record = json.loads((out / "sealed.json").read_bytes())
    p = out / "predictions.npz"
    assert record["sha256"] == sha(p) and not record["heldout_targets_used"]
    arrays = np.load(p)
    keys = [cls.src_entity_col, cls.dst_entity_col]
    truth = pd.read_parquet(d / "test.parquet", columns=keys)
    assert np.array_equal(arrays["source"], truth[cls.src_entity_col].to_numpy())
    from relbench.base import Table

    task = cls.__new__(cls)
    scores = task.evaluate(
        arrays["prediction"],
        target_table=Table(
            df=truth, pkey_col=None, fkey_col_to_pkey_table={}, time_col=None
        ),
    )
    assert all(np.isfinite(v) for v in scores.values())
    record["scores"] = {k: float(v) for k, v in scores.items()}
    print(record, flush=True)
    (out / "score.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    {"predict": predict, "score": score}[sys.argv[1]](sys.argv[2])
