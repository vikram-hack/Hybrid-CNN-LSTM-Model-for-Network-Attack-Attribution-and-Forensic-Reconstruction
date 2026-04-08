"""
Attack Timeline Reconstructor — builds forensic kill-chain timeline from detections.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

# MITRE ATT&CK inspired kill chain phases
KILL_CHAIN_PHASES = [
    "Reconnaissance",
    "Weaponization",
    "Delivery",
    "Exploitation",
    "Installation",
    "Command & Control",
    "Actions on Objectives",
    "Exfiltration",
]

# Attack type → kill chain mapping
ATTACK_KILL_CHAIN = {
    "Normal":      [],
    "Port Scan":   ["Reconnaissance"],
    "DoS":         ["Delivery", "Exploitation", "Actions on Objectives"],
    "DDoS":        ["Delivery", "Exploitation", "Actions on Objectives"],
    "Brute Force": ["Reconnaissance", "Delivery", "Exploitation", "Installation"],
    "Botnet":      ["Installation", "Command & Control", "Actions on Objectives"],
    "R2L/U2R":     ["Reconnaissance", "Delivery", "Exploitation", "Installation", "Actions on Objectives"],
    "APT":         ["Reconnaissance", "Weaponization", "Delivery", "Exploitation",
                    "Installation", "Command & Control", "Actions on Objectives", "Exfiltration"],
}

ATTACK_TECHNIQUES = {
    "Reconnaissance": ["T1595 – Active Scanning", "T1590 – Gather Victim Network Info", "T1046 – Network Service Discovery"],
    "Weaponization":  ["T1587 – Develop Capabilities", "T1588 – Obtain Capabilities"],
    "Delivery":       ["T1190 – Exploit Public-Facing App", "T1566 – Phishing", "T1133 – External Remote Services"],
    "Exploitation":   ["T1059 – Command Scripting", "T1203 – Exploitation for Client Execution"],
    "Installation":   ["T1053 – Scheduled Task", "T1543 – Create System Process", "T1078 – Valid Accounts"],
    "Command & Control": ["T1071 – App Layer Protocol", "T1095 – Non-App Layer Protocol", "T1572 – Protocol Tunneling"],
    "Actions on Objectives": ["T1486 – Data Encrypted for Impact", "T1498 – Network DoS", "T1529 – System Shutdown"],
    "Exfiltration":   ["T1041 – Exfil Over C2 Channel", "T1048 – Exfil Over Alt Protocol", "T1567 – Exfil Over Web Service"],
}

SEVERITY_MAP = {
    "Normal":      0,
    "Port Scan":   2,
    "Brute Force": 3,
    "DoS":         4,
    "DDoS":        4,
    "Botnet":      4,
    "R2L/U2R":     4,
    "APT":         5,
}

SEVERITY_LABELS = {0: "None", 1: "Info", 2: "Low", 3: "Medium", 4: "High", 5: "Critical"}


def reconstruct_attack_timeline(detections_df: pd.DataFrame) -> list:
    """
    Reconstruct sequential attack timeline from detection events.

    Returns list of timeline event dicts sorted chronologically.
    """
    if detections_df is None or len(detections_df) == 0:
        return _generate_synthetic_timeline()

    events = []
    for _, row in detections_df.iterrows():
        attack_type = row.get("attack_type", "Normal")
        if attack_type == "Normal":
            continue

        phases = ATTACK_KILL_CHAIN.get(attack_type, [])
        severity = SEVERITY_MAP.get(attack_type, 1)

        for i, phase in enumerate(phases):
            ts = row.get("timestamp", datetime.now())
            if isinstance(ts, str):
                ts = pd.to_datetime(ts)

            # Slightly stagger phases
            phase_time = ts + timedelta(minutes=i * random.uniform(0.5, 3))

            techniques = ATTACK_TECHNIQUES.get(phase, ["Unknown technique"])
            technique = random.choice(techniques)

            events.append({
                "timestamp":    phase_time,
                "attack_type":  attack_type,
                "phase":        phase,
                "phase_index":  KILL_CHAIN_PHASES.index(phase) if phase in KILL_CHAIN_PHASES else 0,
                "technique":    technique,
                "src_ip":       row.get("src_ip", "Unknown"),
                "dst_ip":       row.get("dst_ip", "Unknown"),
                "severity":     severity,
                "severity_label": SEVERITY_LABELS.get(severity, "Unknown"),
                "confidence":   float(row.get("confidence", random.uniform(0.7, 0.99))),
            })

    if not events:
        return _generate_synthetic_timeline()

    events.sort(key=lambda e: e["timestamp"])
    return events


def _generate_synthetic_timeline(n_events=40):
    """Generate a synthetic multi-stage attack timeline for demo."""
    random.seed(42)
    base = datetime(2024, 3, 15, 8, 0, 0)
    events = []

    # Simulate an APT-style multi-stage attack
    scenario = [
        ("Port Scan",   "Reconnaissance",       0,   15),
        ("Port Scan",   "Reconnaissance",       18,  25),
        ("Brute Force", "Delivery",             40,  55),
        ("Brute Force", "Exploitation",         60,  80),
        ("APT",         "Installation",         90,  110),
        ("APT",         "Command & Control",    120, 180),
        ("Botnet",      "Command & Control",    150, 200),
        ("APT",         "Actions on Objectives",210, 250),
        ("APT",         "Exfiltration",         270, 320),
        ("DDoS",        "Actions on Objectives",280, 300),
    ]

    attacker_ips = ["185.234.217.45", "103.28.54.112", "45.90.12.234"]
    victim_ips   = ["192.168.1.10",   "192.168.1.25",  "10.0.0.50"]

    for attack_type, phase, t_min, t_max in scenario:
        n = random.randint(2, 5)
        for _ in range(n):
            t = base + timedelta(minutes=random.uniform(t_min, t_max))
            technique = random.choice(ATTACK_TECHNIQUES.get(phase, ["Unknown"]))
            severity = SEVERITY_MAP.get(attack_type, 1)
            events.append({
                "timestamp":     t,
                "attack_type":   attack_type,
                "phase":         phase,
                "phase_index":   KILL_CHAIN_PHASES.index(phase) if phase in KILL_CHAIN_PHASES else 0,
                "technique":     technique,
                "src_ip":        random.choice(attacker_ips),
                "dst_ip":        random.choice(victim_ips),
                "severity":      severity,
                "severity_label": SEVERITY_LABELS.get(severity, "Unknown"),
                "confidence":    round(random.uniform(0.78, 0.99), 3),
            })

    events.sort(key=lambda e: e["timestamp"])
    return events


def get_kill_chain_summary(events: list) -> pd.DataFrame:
    """Summarize events by kill chain phase."""
    if not events:
        return pd.DataFrame()

    df = pd.DataFrame(events)
    summary = df.groupby("phase").agg(
        count=("phase", "count"),
        avg_confidence=("confidence", "mean"),
        attack_types=("attack_type", lambda x: ", ".join(sorted(set(x)))),
        first_seen=("timestamp", "min"),
        last_seen=("timestamp", "max"),
    ).reset_index()

    # Add phase order
    summary["phase_order"] = summary["phase"].apply(
        lambda p: KILL_CHAIN_PHASES.index(p) if p in KILL_CHAIN_PHASES else 99
    )
    summary = summary.sort_values("phase_order")
    return summary


def get_attack_graph_data(events: list) -> dict:
    """Build network graph data (nodes + edges) for attack propagation visualization."""
    if not events:
        return {"nodes": [], "edges": []}

    df = pd.DataFrame(events)
    nodes = {}
    edges = []

    for _, row in df.iterrows():
        src = row["src_ip"]
        dst = row["dst_ip"]

        if src not in nodes:
            nodes[src] = {"id": src, "type": "attacker", "count": 0}
        if dst not in nodes:
            nodes[dst] = {"id": dst, "type": "victim", "count": 0}

        nodes[src]["count"] += 1
        key = f"{src}→{dst}"
        edges.append({"src": src, "dst": dst, "attack": row["attack_type"], "phase": row["phase"]})

    return {"nodes": list(nodes.values()), "edges": edges}
