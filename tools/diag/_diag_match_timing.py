"""Wall time for one build_pair match (the unit of corpus collection)."""
import contextlib, io, random, sys, time
sys.path.insert(0, r"D:\PLOFA\plofa")
sys.path.insert(0, r"D:\PLOFA\plofa\tools\diag")
from _diag_chance_coords import build_pair
random.seed(123)
t0 = time.time()
with contextlib.redirect_stdout(io.StringIO()):
    build_pair("Oxton", "Natrican").simulate()
print("one match: %.2f s" % (time.time() - t0))
