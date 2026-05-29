import json
import argparse
import os
def get_zigzag_imc_parameters(file_path):
    files = os.listdir(file_path)
    res = []
    for file in files:
        if file.endswith('.json'):
            res.append(file)
    paths = [os.path.join(file_path, basename) for basename in res]
    most_recent = max(paths, key = os.path.getctime)
    print("Opening results file ",most_recent)
    file = open(most_recent)
    data = json.load(file)
    operational_energy = data['outputs']['energy']['energy_total']
    latency_computation = data['outputs']['latency']['computation']
    latency_data_on = data['outputs']['latency']['data_onloading']
    latency_data_off = data['outputs']['latency']['data_offloading']
    latency_total = latency_computation + latency_data_on + latency_data_off
    return operational_energy, latency_total

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', type=str)
    args = parser.parse_args()
    energy, latency = get_zigzag_imc_parameters(args.path)
    print('Energy: ' + str(energy) + ' Latency: ' + str(latency))

