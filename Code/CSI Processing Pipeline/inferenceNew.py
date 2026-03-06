"""

How to run:
sudo mkdir -p /tmp/csi_live   #Creates directory to store .pcaps temporarily
sudo tcpdump -i wlan0 dst port 5500 -vv -U -G 1 -w "/tmp/csi_live/csi_%Y%m%d_%H%M%S.pcap" -#Creates a pcap file every second
sudo tcpdump -i wlan0 dst port 5500 -vv -G 5 -W 20 -U -w "/tmp/csi_live/csi_%Y%m%d_%H%M%S.pcap"


Might be able to read a stream from csikit instead of repeatedly creating .pcap files - not sure if possible

"""
import os
import time
import glob
import numpy as np
from datetime import datetime, timezone
from typing import List, Tuple, Optional
import traceback

from CSIKit.reader import get_reader
from CSIKit.util import csitools
from CSIKit.filters.statistical import running_mean

import joblib
