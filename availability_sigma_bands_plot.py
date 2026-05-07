"""
Six Sigma Distribution Analysis - Sigma Bands Annotated
Creates a histogram with normal distribution curve and sigma band shadings
Similar to the temperature distribution plot provided
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import json

# Load data
daily_results = pd.read_csv(r'c:\Users\basus\Downloads\mdapi\six_sigma_daily_reliability.csv')

with open(r'c:\Users\basus\Downloads\mdapi\six_sigma_reliability_summary.json', 'r') as f:
    summary = json.load(f)

# Get availability data
data = daily_results['availability_pct'].values
n = len(data)
mu = np.mean(data)
sigma = np.std(data)

# Create figure
fig, ax = plt.subplots(figsize=(16, 9))

# Create histogram
counts, bins, patches = ax.hist(data, bins=25, density=True, alpha=0.7, 
                                color='#e8f4f8', edgecolor='#2c3e50', linewidth=1.5, label='Data histogram')

# Create normal distribution curve
x = np.linspace(mu - 4*sigma, mu + 4*sigma, 1000)
normal_dist = norm.pdf(x, mu, sigma)
ax.plot(x, normal_dist, color='#2980b9', linewidth=3, label='Normal distribution')

# Define sigma levels and colors
sigma_levels = [
    (mu - 3*sigma, mu - 2*sigma, '#ffcccc', 'Rose'),  # Outside 2σ (lower)
    (mu - 2*sigma, mu - 1*sigma, '#ffe6cc', 'Amber'),  # 1σ to 2σ (lower)
    (mu - 1*sigma, mu + 1*sigma, '#ccffcc', 'Green'),  # Within 1σ
    (mu + 1*sigma, mu + 2*sigma, '#ffe6cc', 'Amber'),  # 1σ to 2σ (upper)
    (mu + 2*sigma, mu + 3*sigma, '#ffcccc', 'Rose'),   # Outside 2σ (upper)
]

# Apply shading
for lower, upper, color, _ in sigma_levels:
    ax.axvspan(lower, upper, alpha=0.15, color=color)

# Add sigma band lines and labels
sigma_markers = [
    (mu - 3*sigma, 'μ-3σ', '#d73027'),
    (mu - 2*sigma, 'μ-2σ', '#fc8d59'),
    (mu - 1*sigma, 'μ-σ', '#fee090'),
    (mu, 'Mean (μ)', '#000000'),
    (mu + 1*sigma, 'μ+σ', '#fee090'),
    (mu + 2*sigma, 'μ+2σ', '#fc8d59'),
    (mu + 3*sigma, 'μ+3σ', '#d73027'),
]

for x_pos, label, color in sigma_markers:
    if label == 'Mean (μ)':
        ax.axvline(x_pos, color=color, linestyle='--', linewidth=2.5, zorder=3)
    else:
        ax.axvline(x_pos, color=color, linestyle=':', linewidth=1.8, alpha=0.7, zorder=2)
    
    # Add text labels
    y_pos = np.max(normal_dist) * 0.95
    ax.text(x_pos, y_pos, label, rotation=0, ha='center', va='top', 
            fontsize=9, fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', 
            facecolor='white', alpha=0.8, edgecolor='gray'))

# Calculate percentages within sigma bands
within_1sigma = np.sum((data >= mu - sigma) & (data <= mu + sigma)) / n * 100
within_2sigma = np.sum((data >= mu - 2*sigma) & (data <= mu + 2*sigma)) / n * 100
within_3sigma = np.sum((data >= mu - 3*sigma) & (data <= mu + 3*sigma)) / n * 100

# Add statistics box
stats_text = (f'n = {n:,}\n'
              f'μ = {mu:.2f}%\n'
              f'σ = {sigma:.2f}%\n\n'
              f'Within 1σ: {within_1sigma:.2f}%\n'
              f'Within 2σ: {within_2sigma:.2f}%\n'
              f'Within 3σ: {within_3sigma:.2f}%')

ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=11, 
        verticalalignment='top', fontfamily='monospace', fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.95, edgecolor='black', linewidth=2))

# Styling
ax.set_xlabel('Daily Availability (%)', fontsize=13, fontweight='bold')
ax.set_ylabel('Density', fontsize=13, fontweight='bold')
ax.set_title('Dataset-Level Availability Distribution (Cleaned) - Sigma Bands Annotated', 
             fontsize=14, fontweight='bold', pad=20)

# Add legend
legend_elements = [
    plt.Rectangle((0,0),1,1, facecolor='#ccffcc', alpha=0.3, edgecolor='black', label='Within 1σ (68%)'),
    plt.Rectangle((0,0),1,1, facecolor='#ffe6cc', alpha=0.3, edgecolor='black', label='1σ to 2σ (27%)'),
    plt.Rectangle((0,0),1,1, facecolor='#ffcccc', alpha=0.3, edgecolor='black', label='Outside 2σ (5%)'),
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=11, framealpha=0.95, edgecolor='black', fancybox=True)

# Grid
ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
ax.set_axisbelow(True)

# Add shading description at bottom
shading_text = 'Shading: green = within 1σ, amber = 1σ to 2σ, rose = outside 2σ'
fig.text(0.5, 0.02, shading_text, ha='center', fontsize=11, style='italic', 
         bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig(r'c:\Users\basus\Downloads\mdapi\availability_distribution_sigma_bands.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print("✓ Saved: availability_distribution_sigma_bands.png")

# ========== ADDITIONAL: Monthly Availability Distribution with Sigma Bands ==========
fig2, axes = plt.subplots(2, 2, figsize=(18, 12))

monthly_data = daily_results.copy()
monthly_data['month'] = monthly_data['date'].str[-3:]
months = sorted(monthly_data['month'].unique())

# Select 4 representative months
selected_months = ['JAN', 'APR', 'JUL', 'OCT']
month_colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']

for idx, (ax, month, color) in enumerate(zip(axes.flat, selected_months, month_colors)):
    month_avail = monthly_data[monthly_data['month'] == month]['availability_pct'].values
    
    m_n = len(month_avail)
    m_mu = np.mean(month_avail)
    m_sigma = np.std(month_avail)
    
    # Histogram
    ax.hist(month_avail, bins=12, density=True, alpha=0.7, color=color, 
            edgecolor='#2c3e50', linewidth=1.2, label='Data histogram')
    
    # Normal curve
    x_month = np.linspace(m_mu - 4*m_sigma, m_mu + 4*m_sigma, 500)
    normal_month = norm.pdf(x_month, m_mu, m_sigma)
    ax.plot(x_month, normal_month, color='#2c3e50', linewidth=2.5, label='Normal distribution')
    
    # Sigma shading
    sigma_levels_month = [
        (m_mu - 3*m_sigma, m_mu - 2*m_sigma, '#ffcccc'),
        (m_mu - 2*m_sigma, m_mu - 1*m_sigma, '#ffe6cc'),
        (m_mu - 1*m_sigma, m_mu + 1*m_sigma, '#ccffcc'),
        (m_mu + 1*m_sigma, m_mu + 2*m_sigma, '#ffe6cc'),
        (m_mu + 2*m_sigma, m_mu + 3*m_sigma, '#ffcccc'),
    ]
    
    for lower, upper, shade_color in sigma_levels_month:
        ax.axvspan(lower, upper, alpha=0.15, color=shade_color)
    
    # Mean line
    ax.axvline(m_mu, color='#2c3e50', linestyle='--', linewidth=2, alpha=0.8)
    
    # Stats
    within_1s = np.sum((month_avail >= m_mu - m_sigma) & (month_avail <= m_mu + m_sigma)) / m_n * 100
    within_2s = np.sum((month_avail >= m_mu - 2*m_sigma) & (month_avail <= m_mu + 2*m_sigma)) / m_n * 100
    
    stats_month = (f'{month}\nn={m_n}\nμ={m_mu:.1f}%\nσ={m_sigma:.2f}%\n\n'
                   f'1σ: {within_1s:.0f}%\n2σ: {within_2s:.0f}%')
    
    ax.text(0.02, 0.98, stats_month, transform=ax.transAxes, fontsize=9, 
            verticalalignment='top', fontfamily='monospace', fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))
    
    ax.set_xlabel('Availability (%)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Density', fontsize=11, fontweight='bold')
    ax.set_title(f'{month} Availability Distribution', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax.set_axisbelow(True)

fig2.suptitle('Monthly Availability Distributions - Sigma Band Analysis\nShading: green = 1σ, amber = 1-2σ, rose = >2σ', 
              fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig(r'c:\Users\basus\Downloads\mdapi\monthly_availability_sigma_bands.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print("✓ Saved: monthly_availability_sigma_bands.png")

# ========== COMPARISON TABLE ==========
print("\n" + "="*80)
print("SIGMA DISTRIBUTION ANALYSIS")
print("="*80)
print(f"\nOVERALL DATASET:")
print(f"  Samples (n): {n}")
print(f"  Mean (μ): {mu:.2f}%")
print(f"  Std Dev (σ): {sigma:.2f}%")
print(f"  Range: {np.min(data):.2f}% - {np.max(data):.2f}%")
print(f"\nTHEORETICAL vs ACTUAL (% of data within bounds):")
print(f"  Within 1σ:  Theoretical=68.27%  |  Actual={within_1sigma:.2f}%")
print(f"  Within 2σ:  Theoretical=95.45%  |  Actual={within_2sigma:.2f}%")
print(f"  Within 3σ:  Theoretical=99.73%  |  Actual={within_3sigma:.2f}%")

print(f"\nMONTHLY COMPARISON:")
for month in selected_months:
    month_avail = monthly_data[monthly_data['month'] == month]['availability_pct'].values
    m_n = len(month_avail)
    m_mu = np.mean(month_avail)
    m_sigma = np.std(month_avail)
    within_1s = np.sum((month_avail >= m_mu - m_sigma) & (month_avail <= m_mu + m_sigma)) / m_n * 100
    print(f"  {month}: μ={m_mu:.2f}% ± {m_sigma:.2f}% (n={m_n}), Within 1σ: {within_1s:.1f}%")

print("\n" + "="*80)

plt.show()
