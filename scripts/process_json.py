import json
import os
import glob

def process_json(file_path):
    files = os.listdir(file_path)
    paths = [os.path.join(file_path, basename) for basename in files]
    most_recent = max(paths, key = os.path.getctime)
    file = open(most_recent)
    data = json.load(file)
    metric = data['outputs']['energy']['energy_total']
    file.close()
    return metric

def main():
    file_name = r'C:\Users\lotte\Documents\nsga-net\zigzag\results'
    process_json(file_name)
    #metric = process_json(file_name)
    #print(metric)

if __name__ == "__main__":
    main()
