import random
import pandas as pd
import time


# =========================================
# SIMULATE TRAFFIC
# =========================================

def generate_traffic():

    devices = [
        "PC1",
        "PC2",
        "PC3",
        "IoT1",
        "IoT2",
        "Server"
    ]

    traffic = {

        "source": random.choice(devices),

        "destination": random.choice(devices),

        "packet_size": random.randint(50, 1500),

        "duration": round(random.uniform(0.1, 5.0), 2),

        "protocol": random.choice([
            "TCP",
            "UDP",
            "ICMP"
        ])
    }

    return traffic


# =========================================
# STREAM TRAFFIC
# =========================================

if __name__ == "__main__":

    while True:

        traffic = generate_traffic()

        df = pd.DataFrame([traffic])

        print(df)

        time.sleep(1)