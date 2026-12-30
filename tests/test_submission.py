"""Submission script: link parsing, file name and the abstract rule of the final hand-out."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_submission", ROOT / "scripts" / "make_submission.py")
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)


@pytest.mark.parametrize("url", [
    "https://youtu.be/abcDEF123-_", "https://youtu.be/abcDEF123-_?si=xyz", "https://www.youtube.com/watch?v=abcDEF123-_",
    "https://www.youtube.com/watch?app=desktop&v=abcDEF123-_&t=3s", "https://youtube.com/shorts/abcDEF123-_"])
def test_video_id(url):
    assert ms.video_id(url) == "abcDEF123-_"


def test_video_id_rejects_other_links():
    with pytest.raises(ValueError):
        ms.video_id("https://youtu.be/YOUR_VIDEO_ID")


def test_video_sentence_and_file_name():
    tex = (r"Student ID: 111} \and Student ID: 222}} \begin{abstract}"
           r"Video presentation: \hfil\mbox{\url{https://youtu.be/YOUR_VIDEO_ID}}. Text.\end{abstract}")
    new, n = ms.VIDEO_RE.subn(lambda m: m.group(1) + "LINK" + m.group(2), tex)
    assert n == 1 and r"\url{LINK}}. Text." in new
    assert ms.file_name(tex) == "111-222_DLFinalPaper.pdf"


def test_day_bootstrap_is_wider_when_days_differ():
    import numpy as np

    from ftr.stats import boot, boot_days
    day = np.repeat(np.arange(20), 50)
    diff = np.random.default_rng(0).normal(size=20)[day] + 0.01 * np.random.default_rng(1).normal(size=1000)
    _, lo, hi = boot(diff, np.random.default_rng(2), 2000)
    m, dlo, dhi = boot_days(diff, day, np.random.default_rng(2), 2000)
    assert m == pytest.approx(diff.mean()) and dlo <= m <= dhi
    assert dhi - dlo > 3 * (hi - lo)
