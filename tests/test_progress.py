import sqlite3
import time
from datetime import datetime, timezone

from kugiri.progress import Job, Speed, download_job, render, stage_a_jobs


def test_stage_a_sums_shards_and_counts_problems(tmp_path):
    (tmp_path / "stage_a_1_shard_0.log").write_text(
        "loading\n[1/10] a cached on50 1%\n[2/10] b 0.9s on50 1%\n[3/10] c SKIPPED ValueError: x\n", encoding="utf-8")
    (tmp_path / "stage_a_1_shard_1.log").write_text("[1/9] d 1.0s FAILED(oom)\n[2/9] e 1.", encoding="utf-8")
    (tmp_path / "bench.log").write_text("[1/5] z 1s\n", encoding="utf-8")
    (job,) = stage_a_jobs(tmp_path, time.time())
    assert (job.name, job.done, job.total, job.problems) == ("Stage A 1", 5, 19, 2)
    assert not job.finished


def test_download_counts_only_listed_songs(tmp_path):
    db = tmp_path / "s.sqlite"
    now = datetime.now(timezone.utc)
    con = sqlite3.connect(db)
    con.execute("create table files (kid text, status text, extracted_at text)")
    con.executemany("insert into files values (?,?,?)", [
        ("a", "extracted", now.isoformat()), ("b", "failed", None), ("c", "pending", None), ("other", "extracted", now.isoformat())])
    con.commit()
    con.close()
    lst = tmp_path / "l.txt"
    lst.write_text("karaokes/a.kara.json\nkaraokes/b.kara.json\nkaraokes/c.kara.json\n", encoding="utf-8")
    job = download_job(db, lst, now.timestamp() + 1)
    assert (job.done, job.total, job.problems) == (2, 3, 1)
    assert job.rate > 0 and job.idle_s < 5


def test_render():
    assert "50.0%  50/100  0.50 songs/s  about 1m left" in render(Job("x", 50, 100, rate=0.5))
    assert "NO ACTIVITY for 20m" in render(Job("x", 50, 100, rate=0.5, idle_s=1200))
    assert "99.9%" in render(Job("x", 9999, 10000))
    assert "finished" in render(Job("x", 5, 5, idle_s=9999))
    render(Job("x", 0, 0))


def test_speed_uses_the_recent_window():
    s = Speed()
    s.update(Job("x", 0, 1000, rate=9), 0)
    j = Job("x", 200, 1000, rate=9)
    s.update(j, 100)
    assert j.rate == 2
