"""
log_parser.py
=============
Parses raw HDFS log files into a structured pandas DataFrame.
Extracts timestamps, log levels, components, content, and block IDs.
"""

import os
import re
import pandas as pd

# ── Configuration ──────────────────────────────────────────────────────────────
CONFIG = {
    "log_pattern": r"(\d{6})\s(\d{6})\s(\d+)\s(\w+)\s([\w.$]+):\s(.+)",
    "block_pattern": r"blk_-?\d+",
    "default_input": os.path.join("sample_data", "sample_HDFS.log"),
    "output_path": os.path.join("data", "parsed_logs.csv"),
    "year_prefix": "20",  # Logs from year 2008 → prefix '20' + '08' = 2008
}


class LogParser:
    """Parses HDFS-style log files into structured DataFrames."""

    def __init__(self, log_path=None):
        """
        Initialize the LogParser.

        Args:
            log_path: Path to the .log file. Defaults to sample log.
        """
        self.log_path = log_path or CONFIG["default_input"]
        self.log_re = re.compile(CONFIG["log_pattern"])
        self.block_re = re.compile(CONFIG["block_pattern"])
        self.df = None

    def parse(self):
        """
        Parse the log file into a pandas DataFrame.

        Returns:
            pd.DataFrame with columns: timestamp, pid, level, component,
            content, block_id. Rows without a block_id are dropped.
        """
        records = []

        try:
            with open(self.log_path, "r", encoding="utf-8") as f:
                raw_lines = f.readlines()
        except FileNotFoundError:
            print(f"[✗] Log file not found: {self.log_path}")
            print("    Run generate_sample.py first to create sample data.")
            return pd.DataFrame()

        for line in raw_lines:
            line = line.strip()
            if not line:
                continue

            match = self.log_re.match(line)
            if not match:
                continue

            date_str, time_str, pid, level, component, content = match.groups()

            # Extract block_id from content
            block_match = self.block_re.search(content)
            block_id = block_match.group(0) if block_match else None

            # Build timestamp: '081109' → '2008-11-09', '203518' → '20:35:18'
            try:
                year = int(CONFIG["year_prefix"] + date_str[:2])
                month = int(date_str[2:4])
                day = int(date_str[4:6])
                hour = int(time_str[:2])
                minute = int(time_str[2:4])
                second = int(time_str[4:6])
                timestamp = pd.Timestamp(
                    year=year, month=month, day=day,
                    hour=hour, minute=minute, second=second
                )
            except (ValueError, IndexError):
                timestamp = pd.NaT

            records.append({
                "timestamp": timestamp,
                "pid": int(pid),
                "level": level,
                "component": component,
                "content": content,
                "block_id": block_id,
            })

        self.df = pd.DataFrame(records)

        # Drop rows without a block_id
        initial_len = len(self.df)
        self.df = self.df.dropna(subset=["block_id"]).reset_index(drop=True)

        self._print_summary(initial_len)
        return self.df

    def _print_summary(self, initial_len):
        """Print a summary of parsing results."""
        if self.df is None or self.df.empty:
            print("[!] No data parsed.")
            return

        total = len(self.df)
        dropped = initial_len - total
        unique_blocks = self.df["block_id"].nunique()
        error_count = (self.df["level"] == "ERROR").sum()
        warn_count = (self.df["level"] == "WARN").sum()

        print("=" * 55)
        print("  LOG PARSING SUMMARY")
        print("=" * 55)
        print(f"  Total lines parsed    : {total}")
        print(f"  Lines dropped (no blk): {dropped}")
        print(f"  Unique block IDs      : {unique_blocks}")
        print(f"  ERROR lines           : {error_count}")
        print(f"  WARN lines            : {warn_count}")
        print("=" * 55)

    def save(self, output_path=None):
        """
        Save the parsed DataFrame to CSV.

        Args:
            output_path: Destination path. Defaults to data/parsed_logs.csv.
        """
        if self.df is None or self.df.empty:
            print("[!] Nothing to save. Run parse() first.")
            return

        out = output_path or CONFIG["output_path"]
        os.makedirs(os.path.dirname(out), exist_ok=True)

        try:
            self.df.to_csv(out, index=False)
            print(f"[✓] Saved parsed logs → {out}")
        except IOError as e:
            print(f"[✗] Failed to save: {e}")


def run_parser(log_path=None):
    """
    Convenience function: parse a log file and save results.

    Args:
        log_path: Path to log file. None uses the default sample.

    Returns:
        pd.DataFrame of parsed logs.
    """
    parser = LogParser(log_path)
    df = parser.parse()
    parser.save()
    return df


if __name__ == "__main__":
    run_parser()
