"""dmkit - perkakas bersama untuk kelas Data Mining berbasis project.

Tujuan paket ini bukan menggantikan scikit-learn, melainkan memaksakan
standar teknis yang disepakati di kelas:

* pembagian data yang benar (berbasis waktu / berkelompok),
* eksperimen berulang multi-seed,
* uji signifikansi statistik saat membandingkan model,
* pemeriksaan kebocoran data,
* tabel hasil siap tempel ke artikel.

Semua modul murni Python dan hanya bergantung pada numpy, pandas, scipy,
dan scikit-learn.
"""

from . import evaluate, leakage, reporting, seeds, splits, stats

__all__ = ["evaluate", "leakage", "reporting", "seeds", "splits", "stats"]
__version__ = "1.0.0"
