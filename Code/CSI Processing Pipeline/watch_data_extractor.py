import csv
from datetime import datetime, timezone

path = "falls.csv"

def get_unix_watch_falls(path):
    """
    :param path: Path to CSV containing fall timestamps from watch
    :return: a list of falls in unix float format
    """
    fall_stamps = []
    with open(path, mode ='r')as file:
        csvFile = csv.reader(file)
        next(csvFile, None)
        for lines in csvFile:
            dt = datetime.fromisoformat(lines[0].replace("Z", "+00:00"))
            fall_stamps.append(float(dt.timestamp()))
    return fall_stamps

#print(get_unix_watch_falls(path))
