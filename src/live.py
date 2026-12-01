"""Optional: parse your own DNS capture, score it, and summarize false positives."""
import hashlib
from pathlib import Path

import pandas as pd

from .domains import clean, is_valid_hostname, split_domain
from .features import extract

QTYPES = {1: "A", 2: "NS", 5: "CNAME", 6: "SOA", 12: "PTR", 15: "MX", 16: "TXT",
          28: "AAAA", 33: "SRV", 64: "SVCB", 65: "HTTPS", 255: "ANY"}
RCODES = {0: "NOERROR", 1: "FORMERR", 2: "SERVFAIL", 3: "NXDOMAIN", 5: "REFUSED"}
SKIP_SUFFIXES = (".arpa", ".local", ".lan", ".home", ".internal", ".localdomain")
CATEGORIES = {  # first keyword match wins; used only to describe false positives
    "CDN / cloud": ["cloudfront", "akamai", "edgekey", "edgesuite", "fastly", "azureedge",
                    "googlevideo", "gvt1", "cloudflare", "amazonaws", "azure", "llnwd"],
    "Telemetry / ads": ["telemetry", "metrics", "analytics", "doubleclick", "ads",
                        "tracking", "events", "sentry", "segment", "adservice"],
    "Platform services": ["microsoft", "windows", "apple", "icloud", "google", "msft",
                          "live.com", "office", "steam", "xbox"],
}


def _hash(ip: str, salt: str) -> str:
    return hashlib.sha256((salt + ip).encode()).hexdigest()[:12]


def parse_pcap(path: Path, salt: str = "change-me") -> pd.DataFrame:
    """One row per DNS packet: query or response. Client IPs are hashed."""
    from scapy.all import DNS, DNSQR, DNSRR, IP, IPv6, PcapReader

    rows = []
    with PcapReader(str(path)) as reader:
        for pkt in reader:
            if not (pkt.haslayer(DNS) and pkt.haslayer(DNSQR)):
                continue
            dns, q = pkt[DNS], pkt[DNSQR]
            ip = pkt[IP] if pkt.haslayer(IP) else pkt[IPv6] if pkt.haslayer(IPv6) else None
            if ip is None:
                continue
            is_resp = int(dns.qr)
            client = ip.dst if is_resp else ip.src
            qname = q.qname.decode(errors="ignore") if isinstance(q.qname, bytes) else str(q.qname)
            rows.append(dict(
                ts=float(pkt.time), client=_hash(client, salt), qname=clean(qname),
                qtype=QTYPES.get(int(q.qtype), str(int(q.qtype))), is_response=is_resp,
                rcode=RCODES.get(int(dns.rcode), str(int(dns.rcode))) if is_resp else None,
                ttl=int(pkt[DNSRR].ttl) if is_resp and pkt.haslayer(DNSRR) else None,
                size=len(pkt)))
    df = pd.DataFrame(rows)
    print(f"Parsed {len(df):,} DNS packets, {df['qname'].nunique():,} unique names")
    return df


def summarize(packets: pd.DataFrame) -> dict:
    q = packets[packets.is_response == 0]
    r = packets[packets.is_response == 1]
    hours = max((packets.ts.max() - packets.ts.min()) / 3600, 1e-9)
    return dict(hours=hours, queries=len(q), unique_names=q.qname.nunique(),
                queries_per_min=len(q) / (hours * 60),
                nxdomain_ratio=(r.rcode == "NXDOMAIN").mean() if len(r) else 0.0)


def score_live(packets, detectors, ngram, words):
    """Score each unique queried name with every fitted detector."""
    q = packets[packets.is_response == 0]
    names = q.groupby("qname").size().rename("queries").reset_index()
    names = names[names.qname.map(is_valid_hostname)
                  & ~names.qname.str.endswith(SKIP_SUFFIXES)].copy()
    parts = names.qname.map(split_domain)
    names["sub"], names["sld"], names["tld"] = zip(*parts)
    names = names[names.sld.str.len() > 0].reset_index(drop=True)
    X = extract(names, ngram, words)
    for name, (det, thr) in detectors.items():
        names[f"score::{name}"] = det.score(X, names)
        names[f"flag::{name}"] = names[f"score::{name}"] > thr
    names["category"] = names.qname.map(categorize)
    return names


def categorize(qname: str) -> str:
    for cat, keys in CATEGORIES.items():
        if any(k in qname for k in keys):
            return cat
    return "Other"


def false_positive_table(scored: pd.DataFrame, hours: float) -> pd.DataFrame:
    """Everything in your traffic is assumed benign, so every flag is a false positive."""
    rows = []
    for col in [c for c in scored.columns if c.startswith("flag::")]:
        f = scored[scored[col]]
        rows.append(dict(detector=col.split("::", 1)[1], flagged_names=len(f),
                         flagged_queries=int(f.queries.sum()),
                         false_alarms_per_hour=f.queries.sum() / hours,
                         share_of_names=len(f) / max(len(scored), 1)))
    return pd.DataFrame(rows)
