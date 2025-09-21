import pandas as pd
import matplotlib.pyplot as plt

# ── Configure Times New Roman font for journal-quality figure ────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "cm",
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,      # legend text
    "legend.title_fontsize": 12
})

# ── Load your CSV, only keep cols 0,1,2 and skip blank/comma-only lines ─────
df = pd.read_csv(
    r'E:\Github\pose\datasets\statistics\PID_Tuned_reduced_P=0.0010_I(BEST).csv',         
    header=None,
    usecols=[0, 1, 2],              # only time, setpoint, estimate
    names=['time', 'setpoint', 'estimate'],
    skip_blank_lines=True,
    engine='python'                 # more forgiving about ragged rows
)

# ── Drop rows where time is NaN (the all-comma rows) ─────────────────────────
df = df[df['time'].notna()]

# Optionally: convert to numeric (in case of stray whitespace)
df['time']     = pd.to_numeric(df['time'],     errors='coerce')
df['setpoint'] = pd.to_numeric(df['setpoint'], errors='coerce')
df['estimate'] = pd.to_numeric(df['estimate'], errors='coerce')
df = df.dropna(subset=['time', 'setpoint', 'estimate'])

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6.4, 4.2))

ax.plot(df['time'], df['setpoint'],
        linestyle='--', linewidth=1.2,
        label='Setpoint')
ax.plot(df['time'], df['estimate'],
        linestyle='-', linewidth=1.2,
        label='Estimate')

ax.set_xlabel('Time (s)')
ax.set_ylabel('Value')
ax.set_title('PID Controller Response')
ax.legend(loc='best')
ax.grid(True, which='both', linestyle=':', linewidth=0.5)

plt.tight_layout()
plt.show()
