"""
generate_sample.py
==================
Generates a synthetic HDFS.log file with 2000 lines for demo purposes.
90% normal log lines (INFO) and 10% anomalous lines (ERROR/WARN).
Also generates a matching anomaly_label.csv.
"""

import os
import random
import csv

# ── Configuration ──────────────────────────────────────────────────────────────
CONFIG = {
    "total_lines": 2000,
    "anomaly_ratio": 0.10,
    "min_lines_per_block": 5,
    "max_lines_per_block": 15,
    "output_log": os.path.join("sample_data", "sample_HDFS.log"),
    "output_labels": os.path.join("data", "anomaly_label.csv"),
    "seed": 42,
}

# ── Component and message templates ───────────────────────────────────────────
NORMAL_COMPONENTS = [
    "dfs.DataNode$PacketResponder",
    "dfs.DataNode$DataXceiver",
    "dfs.FSNamesystem",
    "dfs.StateChange",
    "dfs.DataBlockScanner",
]

NORMAL_MESSAGES = [
    "PacketResponder {idx} for block {blk} terminating",
    "Receiving block {blk} src: /10.250.{s1}.{s2}:50010 dest: /10.250.{s3}.{s4}:50010",
    "BLOCK* NameSystem.allocateBlock: /user/root/rand_data. {blk}",
    "BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.250.{s1}.{s2}:50010 is added to {blk} size {sz}",
    "Verification succeeded for {blk}",
    "writeBlock {blk} received exception java.io.IOException: Connection reset by peer",
    "PacketResponder {idx} for block {blk} Interrupted.",
]

ANOMALY_COMPONENTS = [
    "dfs.FSNamesystem",
    "dfs.ReplicationMonitor",
    "dfs.DataNode$DataXceiver",
]

ANOMALY_MESSAGES = [
    "BLOCK* NameSystem.addStoredBlock: Redundant addStoredBlock request received for {blk} on 10.250.{s1}.{s2}:50010 size {sz}",
    "BLOCK* ask 10.250.{s1}.{s2}:50010 to delete {blk}",
    "BLOCK* ask 10.250.{s1}.{s2}:50010 to replicate {blk} to datanode(s) 10.250.{s3}.{s4}:50010",
    "BLOCK* NameSystem.addStoredBlock: addStoredBlock request received for {blk} on 10.250.{s1}.{s2}:50010 size {sz} But it does not belong to any file.",
    "Failed to transfer {blk} to 10.250.{s1}.{s2}:50010 got java.io.IOException: Connection timed out",
    "writeBlock {blk} received exception java.io.IOException: Could not read from stream",
]


def _generate_block_id():
    """Generate a unique block ID with the blk_ prefix and 18-digit random number."""
    sign = random.choice(["", "-"])
    digits = "".join([str(random.randint(0, 9)) for _ in range(18)])
    return f"blk_{sign}{digits}"


def _random_ip_parts():
    """Return a dict of random IP address octets for message formatting."""
    return {
        "s1": random.randint(1, 254),
        "s2": random.randint(1, 254),
        "s3": random.randint(1, 254),
        "s4": random.randint(1, 254),
    }


def _format_message(template, block_id, idx=0):
    """Fill in a log message template with random data."""
    parts = _random_ip_parts()
    parts["blk"] = block_id
    parts["idx"] = idx
    parts["sz"] = random.choice([67108864, 134217728, 33554432, 268435456])
    return template.format(**parts)


def _make_timestamp(base_date="081109", hour_start=20):
    """Generate a random HDFS-style timestamp string pair (date, time)."""
    hour = random.randint(hour_start, 23)
    minute = random.randint(0, 59)
    second = random.randint(0, 59)
    return base_date, f"{hour:02d}{minute:02d}{second:02d}"


def generate_sample_data():
    """Generate the synthetic HDFS log file and anomaly labels CSV."""
    random.seed(CONFIG["seed"])

    os.makedirs("sample_data", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    total_lines = CONFIG["total_lines"]
    anomaly_ratio = CONFIG["anomaly_ratio"]
    min_lpb = CONFIG["min_lines_per_block"]
    max_lpb = CONFIG["max_lines_per_block"]

    # ── Decide how many blocks we need ────────────────────────────────────
    blocks = []
    lines_used = 0
    while lines_used < total_lines:
        n_lines = random.randint(min_lpb, max_lpb)
        if lines_used + n_lines > total_lines:
            n_lines = total_lines - lines_used
        blocks.append(n_lines)
        lines_used += n_lines

    n_blocks = len(blocks)
    n_anomaly_blocks = max(1, int(n_blocks * anomaly_ratio))
    anomaly_indices = set(random.sample(range(n_blocks), n_anomaly_blocks))

    log_lines = []
    labels = []

    for block_idx, n_lines in enumerate(blocks):
        block_id = _generate_block_id()
        is_anomaly = block_idx in anomaly_indices
        labels.append((block_id, "Anomaly" if is_anomaly else "Normal"))

        for i in range(n_lines):
            date, time = _make_timestamp()
            pid = random.randint(100, 999)

            if is_anomaly:
                # Anomalous block: mostly ERROR/WARN lines
                level = random.choice(["ERROR", "ERROR", "WARN", "WARN", "INFO"])
                component = random.choice(ANOMALY_COMPONENTS)
                msg_template = random.choice(ANOMALY_MESSAGES)
            else:
                # Normal block: INFO lines only
                level = "INFO"
                component = random.choice(NORMAL_COMPONENTS)
                msg_template = random.choice(NORMAL_MESSAGES)

            content = _format_message(msg_template, block_id, idx=i)
            line = f"{date} {time} {pid} {level} {component}: {content}"
            log_lines.append(line)

    # ── Write log file ────────────────────────────────────────────────────
    with open(CONFIG["output_log"], "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    print(f"[✓] Generated {len(log_lines)} log lines → {CONFIG['output_log']}")

    # ── Write anomaly labels ──────────────────────────────────────────────
    with open(CONFIG["output_labels"], "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["BlockId", "Label"])
        writer.writerows(labels)
    print(f"[✓] Generated {len(labels)} block labels → {CONFIG['output_labels']}")
    print(f"    Normal: {sum(1 for _, l in labels if l == 'Normal')} | "
          f"Anomaly: {sum(1 for _, l in labels if l == 'Anomaly')}")


if __name__ == "__main__":
    generate_sample_data()
