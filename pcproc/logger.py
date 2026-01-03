import os
import csv
import time

class CsvLogger:
    def __init__(self, out_dir):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.csv_path = os.path.join(out_dir, "timings.csv")
        self._init_csv()

    def _init_csv(self):
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="", encoding="utf-8") as fw:
                w = csv.writer(fw)
                w.writerow(["ts","frame","filter_ms","walls_ms","ground_ms","cluster_ms","total_ms","in_points","out_points"])

    def write(self, frame, timings):
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        with open(self.csv_path, "a", newline="", encoding="utf-8") as fw:
            w = csv.writer(fw)
            w.writerow([ts, frame, timings.get("filter_ms"), timings.get("walls_ms"), timings.get("ground_ms"), timings.get("cluster_ms"), timings.get("total_ms"), timings.get("in_points"), timings.get("out_points")])

class AlertsLogger:
    def __init__(self, out_dir):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.csv_path = os.path.join(out_dir, "alerts.csv")
        self._init_csv()

    def _init_csv(self):
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="", encoding="utf-8") as fw:
                w = csv.writer(fw)
                w.writerow(["ts","frame","event","tid","x","y","z","details"])

    def write(self, frame, event, tid, pos, details=""):
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        x, y, z = (float(pos[0]), float(pos[1]), float(pos[2])) if pos is not None else (None, None, None)
        with open(self.csv_path, "a", newline="", encoding="utf-8") as fw:
            w = csv.writer(fw)
            w.writerow([ts, frame, event, tid, x, y, z, details])
