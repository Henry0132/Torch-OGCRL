from offline_gcrl.agents.crl import CRLAgent
from offline_gcrl.agents.gcbc import GCBCAgent
from offline_gcrl.agents.gciql import GCIQLAgent
from offline_gcrl.agents.gcivl import GCIVLAgent
from offline_gcrl.agents.hiql import HIQLAgent
from offline_gcrl.agents.qrl import QRLAgent

AGENTS = {
    "gcbc": GCBCAgent,
    "gcivl": GCIVLAgent,
    "gciql": GCIQLAgent,
    "hiql": HIQLAgent,
    "qrl": QRLAgent,
    "crl": CRLAgent,
}

__all__ = ["AGENTS", "GCBCAgent", "GCIVLAgent", "GCIQLAgent", "HIQLAgent", "QRLAgent", "CRLAgent"]
