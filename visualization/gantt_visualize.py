import re
from datetime import datetime
import pandas as pd
import plotly.express as px

# Your log file content
log_text = open("log.txt", "r", encoding="utf-8").read()

# Regex patterns to extract time
time_rx = r'\[(\d{2}:\d{2}:\d{2})\]'

# High-Fidelity Regex
gpu_hf_start_rx = r'GPU Worker (\d+) STARTING training for Arch (\d+)'
gpu_hf_end_rx = r'GPU Worker (\d+) FINISHED training for Arch (\d+)'
cpu_hf_start_rx = r'CPU Worker STARTING ZigZag for Arch (\d+)'
cpu_hf_end_rx = r'CPU Worker FINISHED ZigZag for Arch (\d+)'

# Proxy Regex
gpu_proxy_start_rx = r'GPU Worker (\d+) STARTING proxy \(MOTE\) for Arch (px\d+)'
gpu_proxy_end_rx = r'GPU Worker (\d+) FINISHED proxy \(MOTE\) for Arch (px\d+)'
cpu_proxy_start_rx = r'CPU Worker STARTING proxy \(AUE\) for Arch (px\d+)'
cpu_proxy_end_rx = r'CPU Worker FINISHED proxy \(AUE\) for Arch (px\d+)'

tasks = []
gpu_active = {}
cpu_active = {}
active_cpu_lanes = {}

# Pool of available CPU identifiers (Increased to 100 for high proxy concurrency)
available_cpu_lanes = [f"CPU {i+1}" for i in range(100)]

def extract_time(line):
    """Helper to safely extract and parse the timestamp."""
    time_match = re.search(time_rx, line)
    if time_match:
        t_str = time_match.group(1)
        # Plotly needs a full date, so we attach a dummy date to the time
        return datetime.strptime(f"2026-01-01 {t_str}", "%Y-%m-%d %H:%M:%S")
    return None

for line in log_text.strip().split('\n'):
    t_obj = extract_time(line)
    if not t_obj:
        continue

    # --- GPU High-Fidelity ---
    m = re.search(gpu_hf_start_rx, line)
    if m:
        worker, arch = m.groups()
        gpu_active[arch] = t_obj
        continue
    m = re.search(gpu_hf_end_rx, line)
    if m:
        worker, arch = m.groups()
        if arch in gpu_active:
            tasks.append({
                "Worker": f"GPU {worker}",
                "Task Type": "HF Train (GPU)",
                "Architecture": f"Arch {arch}",
                "Start": gpu_active.pop(arch),
                "Finish": t_obj
            })
        continue

    # --- CPU High-Fidelity ---
    m = re.search(cpu_hf_start_rx, line)
    if m:
        arch = m.group(1)
        cpu_active[arch] = t_obj
        lane = available_cpu_lanes.pop(0)
        active_cpu_lanes[arch] = lane
        continue
    m = re.search(cpu_hf_end_rx, line)
    if m:
        arch = m.group(1)
        if arch in cpu_active:
            lane = active_cpu_lanes.pop(arch)
            available_cpu_lanes.append(lane)
            # Sort integer-wise so CPU 10 doesn't jump before CPU 2
            available_cpu_lanes.sort(key=lambda x: int(x.split()[1]))
            tasks.append({
                "Worker": lane,
                "Task Type": "HF ZigZag (CPU)",
                "Architecture": f"Arch {arch}",
                "Start": cpu_active.pop(arch),
                "Finish": t_obj
            })
        continue

    # --- GPU Proxy ---
    m = re.search(gpu_proxy_start_rx, line)
    if m:
        worker, arch = m.groups()
        gpu_active[arch] = t_obj
        continue
    m = re.search(gpu_proxy_end_rx, line)
    if m:
        worker, arch = m.groups()
        if arch in gpu_active:
            tasks.append({
                "Worker": f"GPU {worker}",
                "Task Type": "Proxy MOTE (GPU)",
                "Architecture": f"Arch {arch}",
                "Start": gpu_active.pop(arch),
                "Finish": t_obj
            })
        continue

    # --- CPU Proxy ---
    m = re.search(cpu_proxy_start_rx, line)
    if m:
        arch = m.group(1)
        cpu_active[arch] = t_obj
        lane = available_cpu_lanes.pop(0)
        active_cpu_lanes[arch] = lane
        continue
    m = re.search(cpu_proxy_end_rx, line)
    if m:
        arch = m.group(1)
        if arch in cpu_active:
            lane = active_cpu_lanes.pop(arch)
            available_cpu_lanes.append(lane)
            available_cpu_lanes.sort(key=lambda x: int(x.split()[1]))
            tasks.append({
                "Worker": lane,
                "Task Type": "Proxy AUE (CPU)",
                "Architecture": f"Arch {arch}",
                "Start": cpu_active.pop(arch),
                "Finish": t_obj
            })
        continue

# Create DataFrame
df = pd.DataFrame(tasks)

# Custom sort: Ensure GPUs sit at the top, and CPUs are ordered strictly sequentially
def worker_sort_key(worker_name):
    parts = worker_name.split()
    # GPUs get a negative weight to stay at the top
    weight = -1 if parts[0] == "GPU" else 1
    num = int(parts[1])
    return (weight, num)

df['SortKey'] = df['Worker'].apply(worker_sort_key)
df = df.sort_values(by="SortKey")

# Define distinct colors for the different phases
color_map = {
    "HF Train (GPU)": "#EF553B",
    "HF ZigZag (CPU)": "#00CC96",
    "Proxy MOTE (GPU)": "#AB63FA",
    "Proxy AUE (CPU)": "#636EFA"
}

# Plotly Gantt
fig = px.timeline(
    df,
    x_start="Start",
    x_end="Finish",
    y="Worker",
    color="Task Type",
    color_discrete_map=color_map,
    # text="Architecture",
    hover_data=["Architecture", "Task Type"],
    title="NAS Pipeline Execution Gantt Chart (HF vs Proxy Evals)"
)

# Visual polish
fig.update_yaxes(autorange="reversed")
fig.update_layout(xaxis_title="Time", yaxis_title="Compute Node")

# Show interactive chart
fig.show()