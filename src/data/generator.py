"""
Hybrid CNN-LSTM Network Attack Attribution System
Synthetic Network Traffic Data Generator

Generates realistic network traffic data mimicking NSL-KDD / CICIDS2017 schema.
No external downloads required — everything is synthesized in-memory.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import ipaddress

# ─── Attack class definitions ──────────────────────────────────────────────────
ATTACK_CLASSES = {
    0: "Normal",
    1: "DoS",
    2: "DDoS",
    3: "Port Scan",
    4: "Brute Force",
    5: "Botnet",
    6: "R2L/U2R",
    7: "APT",
}

ATTACK_COLORS = {
    "Normal":      "#22c55e",
    "DoS":         "#ef4444",
    "DDoS":        "#f97316",
    "Port Scan":   "#eab308",
    "Brute Force": "#a855f7",
    "Botnet":      "#06b6d4",
    "R2L/U2R":     "#ec4899",
    "APT":         "#6366f1",
}

# Feature schema inspired by NSL-KDD + CICIDS2017
FEATURE_NAMES = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]


def _random_ip(private=True):
    if private:
        subnets = ["192.168", "10.0", "172.16"]
        subnet = random.choice(subnets)
        return f"{subnet}.{random.randint(1,254)}.{random.randint(1,254)}"
    else:
        # Public IPs from known APT / botnet regions
        first_octets = [45, 52, 103, 118, 185, 194, 198, 203, 212, 220]
        return f"{random.choice(first_octets)}.{random.randint(1,254)}.{random.randint(1,254)}.{random.randint(1,254)}"


def _generate_normal(n):
    rng = np.random.default_rng(42)
    X = np.zeros((n, len(FEATURE_NAMES)))
    X[:, 0]  = rng.exponential(5, n)                   # duration
    X[:, 1]  = rng.choice([0,1,2], n, p=[0.6,0.3,0.1]) # protocol
    X[:, 2]  = rng.choice(range(70), n)                 # service
    X[:, 3]  = rng.choice([0,1,2], n, p=[0.9,0.08,0.02])# flag
    X[:, 4]  = rng.lognormal(8, 1.5, n)                 # src_bytes
    X[:, 5]  = rng.lognormal(7, 1.5, n)                 # dst_bytes
    X[:, 6]  = rng.choice([0,1], n, p=[0.99,0.01])
    X[:, 7]  = rng.choice([0,1,2,3], n, p=[0.97,0.02,0.008,0.002])
    X[:, 8]  = rng.choice([0,1,2], n, p=[0.99,0.008,0.002])
    X[:,9:22] = rng.integers(0, 3, (n,13))
    X[:,22]  = rng.integers(1, 200, n)                  # count
    X[:,23]  = rng.integers(1, 200, n)                  # srv_count
    X[:,24:32] = rng.uniform(0, 0.1, (n,8))             # error rates (low for normal)
    X[:,32:41] = rng.uniform(0, 1, (n,9))
    return X


def _generate_dos(n):
    rng = np.random.default_rng(1)
    X = np.zeros((n, len(FEATURE_NAMES)))
    X[:, 0]  = rng.exponential(0.2, n)                  # very short duration
    X[:, 1]  = rng.choice([0,1,2], n, p=[0.05,0.9,0.05])# mostly TCP
    X[:, 2]  = rng.choice([0,1,2,3], n, p=[0.6,0.2,0.1,0.1])
    X[:, 3]  = rng.choice([0,1,2], n, p=[0.1,0.8,0.1]) # REJ flags common
    X[:, 4]  = rng.lognormal(12, 2, n)                  # huge src_bytes
    X[:, 5]  = rng.uniform(0, 100, n)                   # small dst_bytes
    X[:, 6]  = rng.choice([0,1], n, p=[0.95,0.05])
    X[:, 7]  = rng.choice([0,1,2,3], n, p=[0.3,0.4,0.2,0.1])
    X[:, 8]  = rng.choice([0,1], n, p=[0.9,0.1])
    X[:,9:22] = rng.integers(0, 2, (n,13))
    X[:,22]  = rng.integers(200, 512, n)                 # very high count
    X[:,23]  = rng.integers(200, 512, n)
    X[:,24:32] = rng.uniform(0.7, 1.0, (n,8))           # high error rates
    X[:,32:41] = rng.uniform(0.5, 1.0, (n,9))
    return X


def _generate_ddos(n):
    rng = np.random.default_rng(2)
    X = _generate_dos(n)
    # DDoS: many source hosts to single destination
    X[:, 22]  = rng.integers(400, 512, n)
    X[:, 31]  = rng.uniform(0.9, 1.0, n)               # high dst_host_count
    X[:, 36]  = rng.uniform(0.0, 0.05, n)              # very low srv_diff_host_rate
    return X


def _generate_portscan(n):
    rng = np.random.default_rng(3)
    X = np.zeros((n, len(FEATURE_NAMES)))
    X[:, 0]  = rng.uniform(0, 0.05, n)                 # near-zero duration
    X[:, 1]  = rng.choice([0,1,2], n, p=[0.1,0.85,0.05])
    X[:, 2]  = rng.choice(range(70), n)                # all services hit
    X[:, 3]  = rng.choice([0,1,2], n, p=[0.2,0.3,0.5]) # S0/REJ common
    X[:, 4]  = rng.uniform(0, 500, n)
    X[:, 5]  = rng.uniform(0, 100, n)
    X[:,9:22] = np.zeros((n,13))
    X[:,22]  = rng.integers(1, 50, n)                  # low count per service
    X[:,23]  = rng.integers(1, 10, n)
    X[:,24]  = rng.uniform(0.6, 1.0, n)                # high serror_rate
    X[:,25]  = rng.uniform(0.5, 1.0, n)
    X[:,29]  = rng.uniform(0.8, 1.0, n)                # high diff_srv_rate
    X[:,32:41] = rng.uniform(0.2, 0.9, (n,9))
    return X


def _generate_bruteforce(n):
    rng = np.random.default_rng(4)
    X = np.zeros((n, len(FEATURE_NAMES)))
    X[:, 0]  = rng.uniform(0.1, 5, n)
    X[:, 1]  = rng.choice([0,1,2], n, p=[0.05,0.9,0.05])
    X[:, 2]  = rng.choice([0,21,22,25,80,443], n)      # SSH, FTP, HTTP
    X[:, 3]  = rng.choice([0,1], n, p=[0.4,0.6])
    X[:, 4]  = rng.lognormal(5, 1, n)
    X[:, 5]  = rng.lognormal(4, 1, n)
    X[:,10]  = rng.integers(3, 20, n)                  # many failed logins
    X[:,11]  = rng.choice([0,1], n, p=[0.5,0.5])
    X[:,22]  = rng.integers(50, 200, n)
    X[:,23]  = rng.integers(50, 200, n)
    X[:,26]  = rng.uniform(0.5, 1.0, n)                # high rerror_rate
    X[:,27]  = rng.uniform(0.5, 1.0, n)
    X[:,32:41] = rng.uniform(0.3, 0.8, (n,9))
    return X


def _generate_botnet(n):
    rng = np.random.default_rng(5)
    X = np.zeros((n, len(FEATURE_NAMES)))
    X[:, 0]  = rng.uniform(60, 3600, n)                # long duration (C2 keepalive)
    X[:, 1]  = rng.choice([0,1,2], n, p=[0.3,0.6,0.1])
    X[:, 2]  = rng.choice([80,443,8080,8443], n)       # HTTP/HTTPS ports
    X[:, 3]  = rng.choice([0,1], n, p=[0.05,0.95])
    X[:, 4]  = rng.lognormal(6, 0.5, n)
    X[:, 5]  = rng.lognormal(6, 0.5, n)               # symmetric traffic
    X[:,11]  = rng.choice([0,1], n, p=[0.2,0.8])
    X[:,22]  = rng.integers(10, 100, n)
    X[:,23]  = rng.integers(10, 50, n)
    X[:,24:32] = rng.uniform(0, 0.2, (n,8))            # low error rates (established)
    X[:,28]  = rng.uniform(0.7, 1.0, n)                # high same_srv_rate (beaconing)
    X[:,34]  = rng.uniform(0.0, 0.05, n)               # very low diff_srv
    X[:,32:41] = rng.uniform(0.0, 0.3, (n,9))
    return X


def _generate_r2l_u2r(n):
    rng = np.random.default_rng(6)
    X = np.zeros((n, len(FEATURE_NAMES)))
    X[:, 0]  = rng.uniform(1, 100, n)
    X[:, 1]  = rng.choice([0,1], n, p=[0.3,0.7])
    X[:, 2]  = rng.choice([21,22,23,25,80], n)
    X[:, 3]  = rng.choice([0,1], n, p=[0.1,0.9])
    X[:, 4]  = rng.lognormal(9, 2, n)
    X[:, 5]  = rng.lognormal(8, 2, n)
    X[:,10]  = rng.integers(0, 5, n)
    X[:,11]  = rng.choice([0,1], n, p=[0.3,0.7])
    X[:,12]  = rng.integers(0, 10, n)                  # num_compromised
    X[:,13]  = rng.choice([0,1], n, p=[0.7,0.3])       # root_shell
    X[:,15]  = rng.integers(0, 5, n)                   # num_root
    X[:,22]  = rng.integers(1, 50, n)
    X[:,23]  = rng.integers(1, 20, n)
    X[:,24:32] = rng.uniform(0.1, 0.5, (n,8))
    X[:,32:41] = rng.uniform(0.1, 0.6, (n,9))
    return X


def _generate_apt(n):
    """Advanced Persistent Threat - stealthy, low-and-slow"""
    rng = np.random.default_rng(7)
    X = np.zeros((n, len(FEATURE_NAMES)))
    X[:, 0]  = rng.uniform(300, 7200, n)               # very long duration
    X[:, 1]  = rng.choice([0,1,2], n, p=[0.2,0.7,0.1])
    X[:, 2]  = rng.choice([80,443,53,22], n)           # common legit ports
    X[:, 3]  = rng.choice([0,1], n, p=[0.05,0.95])
    X[:, 4]  = rng.lognormal(7, 1.5, n)
    X[:, 5]  = rng.lognormal(7, 1.5, n)
    X[:,11]  = rng.choice([0,1], n, p=[0.1,0.9])
    X[:,12]  = rng.integers(1, 20, n)                  # compromised hosts
    X[:,13]  = rng.choice([0,1], n, p=[0.5,0.5])
    X[:,15]  = rng.integers(0, 10, n)
    X[:,16]  = rng.integers(0, 5, n)                   # file creations
    X[:,22]  = rng.integers(1, 30, n)                  # very low count (evasion)
    X[:,23]  = rng.integers(1, 15, n)
    X[:,24:32] = rng.uniform(0.0, 0.15, (n,8))         # low error (stealthy)
    X[:,28]  = rng.uniform(0.6, 1.0, n)                # same service (targeted)
    X[:,32:41] = rng.uniform(0.0, 0.25, (n,9))
    return X


def generate_synthetic_dataset(n_samples=60000, random_state=42):
    """
    Generate a synthetic network traffic dataset with realistic distributions.

    Returns
    -------
    df : pd.DataFrame  - Feature matrix with metadata
    """
    np.random.seed(random_state)
    random.seed(random_state)

    # Class distribution (mimics real-world imbalance)
    class_proportions = {
        0: 0.35,   # Normal
        1: 0.15,   # DoS
        2: 0.12,   # DDoS
        3: 0.13,   # Port Scan
        4: 0.10,   # Brute Force
        5: 0.07,   # Botnet
        6: 0.05,   # R2L/U2R
        7: 0.03,   # APT
    }

    generators = {
        0: _generate_normal,
        1: _generate_dos,
        2: _generate_ddos,
        3: _generate_portscan,
        4: _generate_bruteforce,
        5: _generate_botnet,
        6: _generate_r2l_u2r,
        7: _generate_apt,
    }

    frames = []
    base_time = datetime(2024, 1, 1, 0, 0, 0)

    for class_id, proportion in class_proportions.items():
        n = int(n_samples * proportion)
        X = generators[class_id](n)
        df_class = pd.DataFrame(X, columns=FEATURE_NAMES)
        df_class["label"] = class_id
        df_class["attack_type"] = ATTACK_CLASSES[class_id]

        # Add metadata columns
        private = class_id == 0  # normal comes from internal
        df_class["src_ip"] = [_random_ip(private=True) for _ in range(n)]
        df_class["dst_ip"] = [_random_ip(private=(class_id in [0,3,5])) for _ in range(n)]

        # Realistic source IPs for threats
        if class_id in [1, 2, 7]:  # DoS, DDoS, APT — external
            df_class["src_ip"] = [_random_ip(private=False) for _ in range(n)]

        # Timestamps with realistic clustering
        offsets = np.cumsum(np.random.exponential(
            scale=0.5 if class_id == 0 else 0.05, size=n
        ))
        timestamps = [base_time + timedelta(seconds=float(o)) for o in offsets]
        df_class["timestamp"] = timestamps

        # Ports
        common_dst_ports = {
            0: [80, 443, 22, 53, 8080],
            1: [80, 443, 21, 22, 23],
            2: [80, 443, 53],
            3: list(range(20, 9000, 50)),
            4: [22, 21, 3389, 5900, 23],
            5: [80, 443, 8080, 8443],
            6: [21, 22, 23, 25, 80],
            7: [80, 443, 53, 22],
        }
        ports = common_dst_ports.get(class_id, [80])
        df_class["dst_port"] = [random.choice(ports) for _ in range(n)]
        df_class["src_port"] = np.random.randint(1024, 65535, size=n)

        frames.append(df_class)

    df = pd.concat(frames, ignore_index=True).sample(frac=1, random_state=42)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    return df


def get_feature_names():
    return FEATURE_NAMES


def get_attack_classes():
    return ATTACK_CLASSES


def get_attack_colors():
    return ATTACK_COLORS
