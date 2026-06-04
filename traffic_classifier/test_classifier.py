import sys
import os

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from flow_tracker import FlowRecord, extract_features
from classifier import TrafficClassifier
from config import HISTORY_REVAL_PACKETS

def test_override():
    clf = TrafficClassifier()
    key = ("192.168.1.10", "8.8.8.8", 50000, 443, "TCP")
    rec = FlowRecord(key=key)

    # Add dummy packets to bypass the 500 threshold
    for i in range(HISTORY_REVAL_PACKETS + 10):
        # 10us apart, 1000 bytes each
        rec.add_packet(ts_us=i * 10.0, pkt_bytes=1000, is_forward=(i % 2 == 0))

    features = extract_features(rec)

    # 1. Normal classification without history (simulate initial packets)
    res_normal = clf.predict(features, n_packets=rec.n_packets, history=[])
    # The normal prediction might be Browsing or Stream, let's artificially test the override logic 
    # if it doesn't give Browsing by default, we just print our test
    print(f"Normal prediction: {res_normal['predicted_class']}")

    # 2. Re-eval classification with history of 'Browsing'
    history = ["Browsing", "Browsing"]
    res_override = clf.predict(features, n_packets=rec.n_packets, history=history)
    print(f"Override prediction: {res_override['predicted_class']}")

    if res_override['predicted_class'] == "Streaming" and res_override['confidence'] == 0.85:
        print("✅ SUCCESS: Override logic correctly promoted Browsing -> Streaming")
    else:
        print("❌ FAILED: Override logic did not work")

if __name__ == "__main__":
    test_override()
