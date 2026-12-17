"""FREYJA's profiles of a lake (every column, one worker): python freyja_profile.py <lake dir> <out dir>"""
import sys, time, json, pathlib
sys.path.insert(0, r"C:/Projects/DIADA_external/FREYJA")
from app.core.profiling.profiler import DataProfiler, ProfilerConfig
if __name__ == "__main__":
    o = pathlib.Path(sys.argv[2]); o.mkdir(parents=True, exist_ok=True); t = time.perf_counter()
    DataProfiler(ProfilerConfig(datalake_path=pathlib.Path(sys.argv[1]), output_profiles_path=o / "p.csv", max_workers=1, varchar_only=False)).generate_profiles_for_datalake()
    json.dump({"profile_s": time.perf_counter() - t}, open(o / "time.json", "w")); print(time.perf_counter() - t)
