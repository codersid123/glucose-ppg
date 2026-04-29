import pandas as pd
import numpy as np
import os


# ─────────────────────────────────────────────
#  DEXCOM
# ─────────────────────────────────────────────

def load_dexcom(path):
    df = pd.read_csv(path, low_memory=False)

    # Strip whitespace from column names
    df.columns = df.columns.str.strip()

    # Keep only EGV rows
    df = df[df['Event Type'] == 'EGV'].copy()

    # Rename columns
    df = df.rename(columns={
        'Timestamp (YYYY-MM-DDThh:mm:ss)': 'Timestamp',
        'Glucose Value (mg/dL)'          : 'Value'
    })

    df = df[['Timestamp', 'Value']].copy()
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df['Value']     = pd.to_numeric(df['Value'], errors='coerce')
    df = df.dropna(subset=['Timestamp', 'Value'])
    df = df.sort_values('Timestamp').reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
#  BVP — 40M rows, load only a date range
#  Use load_bvp_range() for actual work
#  Use load_bvp_sample() just to verify format
# ─────────────────────────────────────────────

def load_bvp_sample(path, n=500):
    """
    Load just the first n rows to verify the file.
    Never load all 40M rows — will freeze your laptop.
    """
    df = pd.read_csv(path, nrows=n)
    df.columns = df.columns.str.strip()
    df = df.iloc[:, :2].copy()
    df.columns = ['Timestamp', 'Value']
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df['Value']     = pd.to_numeric(df['Value'], errors='coerce')
    df = df.dropna()
    return df


def load_bvp_range(path, start_time, end_time, chunksize=100_000):
    """
    Load only BVP rows within a specific time window.
    This is how you should always load BVP — never all at once.

    start_time, end_time: pandas Timestamp or datetime string
    e.g. load_bvp_range(path, '2020-02-13 15:00', '2020-02-13 16:00')
    """
    start_time = pd.Timestamp(start_time)
    end_time   = pd.Timestamp(end_time)

    chunks = []
    for chunk in pd.read_csv(path, chunksize=chunksize):
        chunk.columns = chunk.columns.str.strip()
        chunk = chunk.iloc[:, :2].copy()
        chunk.columns = ['Timestamp', 'Value']
        chunk['Timestamp'] = pd.to_datetime(chunk['Timestamp'], errors='coerce')
        chunk['Value']     = pd.to_numeric(chunk['Value'], errors='coerce')
        chunk = chunk.dropna()

        # Keep only rows in the time window
        mask = (chunk['Timestamp'] >= start_time) & \
               (chunk['Timestamp'] <= end_time)
        filtered = chunk[mask]

        if len(filtered) > 0:
            chunks.append(filtered)

        # Stop reading once we're past the end time
        if len(chunk) > 0 and chunk['Timestamp'].max() > end_time:
            break

    if chunks:
        result = pd.concat(chunks, ignore_index=True)
        return result.sort_values('Timestamp').reset_index(drop=True)
    else:
        return pd.DataFrame(columns=['Timestamp', 'Value'])


# ─────────────────────────────────────────────
#  HR  — format: 2/13/20 15:29
# ─────────────────────────────────────────────

def load_hr(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.iloc[:, :2].copy()
    df.columns = ['Timestamp', 'Value']
    df['Timestamp'] = pd.to_datetime(df['Timestamp'],
                                      format='%m/%d/%y %H:%M',
                                      errors='coerce')
    df['Value'] = pd.to_numeric(df['Value'], errors='coerce')
    df = df.dropna().sort_values('Timestamp').reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
#  EDA  — format: 2020-02-13 15:28:50.000
# ─────────────────────────────────────────────

def load_eda(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.iloc[:, :2].copy()
    df.columns = ['Timestamp', 'Value']
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df['Value']     = pd.to_numeric(df['Value'], errors='coerce')
    df = df.dropna().sort_values('Timestamp').reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
#  TEMP  — format: 2020-02-13 15:28:50.000
# ─────────────────────────────────────────────

def load_temp(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.iloc[:, :2].copy()
    df.columns = ['Timestamp', 'Value']
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df['Value']     = pd.to_numeric(df['Value'], errors='coerce')
    df = df.dropna().sort_values('Timestamp').reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
#  IBI
# ─────────────────────────────────────────────

def load_ibi(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.iloc[:, :2].copy()
    df.columns = ['Timestamp', 'Value']
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df['Value']     = pd.to_numeric(df['Value'], errors='coerce')
    df = df.dropna().sort_values('Timestamp').reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
#  ACC  — datetime, X, Y, Z
# ─────────────────────────────────────────────

def load_acc(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.iloc[:, :4].copy()
    df.columns = ['Timestamp', 'X', 'Y', 'Z']
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    for col in ['X', 'Y', 'Z']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna().sort_values('Timestamp').reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
#  FOOD LOG
# ─────────────────────────────────────────────

def load_food(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    if 'time_begin' in df.columns:
        df['time_begin'] = pd.to_datetime(df['time_begin'], errors='coerce')
    if 'time_end' in df.columns:
        df['time_end'] = pd.to_datetime(df['time_end'], errors='coerce')
    return df


# ─────────────────────────────────────────────
#  FIND FILE
# ─────────────────────────────────────────────

def find_file(folder, signal_name, pid):
    candidates = [
        f'{signal_name}_{pid}.csv',
        f'{signal_name}.csv',
        f'{signal_name.lower()}_{pid}.csv',
        f'{signal_name.lower()}.csv',
    ]
    for name in candidates:
        full_path = os.path.join(folder, name)
        if os.path.exists(full_path):
            return full_path
    return None


# ─────────────────────────────────────────────
#  LOAD ALL SIGNALS FOR ONE PARTICIPANT
#  NOTE: BVP is NOT loaded here — too large.
#        Use load_bvp_sample() to verify format
#        Use load_bvp_range() for actual work
# ─────────────────────────────────────────────

def load_bvp_downsampled(path, target_hz=4):
    """
    Load entire BVP file downsampled to target_hz.
    Reads in chunks to avoid memory crash, then resamples.
    
    At 4 Hz instead of 64 Hz:
      - File shrinks from 40M to 2.5M rows
      - Loads in ~30 seconds instead of never
      - Still sufficient for HRV feature extraction
    """
    print(f"    Loading BVP file (downsampling to {target_hz} Hz)...")
    chunks = []
    chunk_size = 500_000

    for i, chunk in enumerate(pd.read_csv(path,
                                           chunksize=chunk_size)):
        chunk.columns = chunk.columns.str.strip()
        chunk = chunk.iloc[:, :2].copy()
        chunk.columns = ['Timestamp', 'Value']
        chunk['Timestamp'] = pd.to_datetime(chunk['Timestamp'],
                                             errors='coerce')
        chunk['Value'] = pd.to_numeric(chunk['Value'],
                                        errors='coerce')
        chunk = chunk.dropna()
        chunks.append(chunk)

        if (i + 1) % 10 == 0:
            print(f"    ...read {(i+1)*chunk_size:,} rows so far")

    print(f"    Concatenating chunks...")
    full = pd.concat(chunks, ignore_index=True)
    full = full.sort_values('Timestamp').reset_index(drop=True)

    print(f"    Resampling to {target_hz} Hz...")
    full = full.set_index('Timestamp')
    resample_rule = f'{int(1000/target_hz)}ms'
    full = (full.resample(resample_rule)
                .mean()
                .dropna()
                .reset_index())

    print(f"    Done! {len(full):,} rows at {target_hz} Hz")
    return full


def load_participant(pid, base_path=None):
    if base_path is None:
        raise ValueError("base_path is required. Pass DATA_PATH from env_setup.")

    folder = os.path.join(base_path, pid)
    print(f"\nLoading participant {pid}...")

    if not os.path.exists(folder):
        print(f"ERROR: Folder not found — {folder}")
        return None

    # Store file paths for large files
    bvp_path = find_file(folder, 'BVP', pid)

    loaders = {
        'glucose': (load_dexcom, 'Dexcom'),
        'hr'     : (load_hr,     'HR'),
        'eda'    : (load_eda,    'EDA'),
        'temp'   : (load_temp,   'TEMP'),
        'ibi'    : (load_ibi,    'IBI'),
        'acc'    : (load_acc,    'ACC'),
        'food'   : (load_food,   'Food_Log'),
    }

    data = {}

    # Load all normal-sized signals
    for signal, (loader_fn, base_name) in loaders.items():
        path = find_file(folder, base_name, pid)
        if path is None:
            print(f"  WARNING: No file found for {signal}")
            data[signal] = None
            continue
        try:
            df = loader_fn(path)
            data[signal] = df
            print(f"  {signal:<8}: {len(df):>8,} rows  |  "
                  f"{df.iloc[0, 0]}  →  {df.iloc[-1, 0]}")
        except Exception as e:
            print(f"  ERROR loading {signal}: {e}")
            data[signal] = None

    # BVP: store path only, load on demand
    data['bvp_path'] = bvp_path
    if bvp_path:
        sample = load_bvp_sample(bvp_path, n=5)
        print(f"  {'ppg':<8}: TOO LARGE to load fully — path stored")
        print(f"             Sample: {sample['Timestamp'].iloc[0]}  "
              f"value={sample['Value'].iloc[0]}")
        print(f"             Use load_bvp_range(data['bvp_path'], start, end)"
              f" to load a window")
    else:
        print(f"  WARNING: BVP file not found")

    return data