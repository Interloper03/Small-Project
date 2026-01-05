import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# Student ID: 24165296

def calculate_fourier(days, passengers, terms=8):
    # Frequency
    period = 365
    omega = 2 * 3.14159 / period

    matrix_list = [np.ones(len(days))]
    
    for k in range(1, terms + 1):
        matrix_list.append(np.cos(k * omega * days))
        matrix_list.append(np.sin(k * omega * days))

    a_matrix = np.column_stack(matrix_list)
    coeffs = np.linalg.lstsq(a_matrix, passengers, rcond=None)[0]

    # Coefficients
    c_coeffs = np.zeros(terms + 1)
    s_coeffs = np.zeros(terms + 1)
    c_coeffs[0] = coeffs[0] 
    
    for i in range(1, terms + 1):
        c_coeffs[i] = coeffs[2 * i - 1]
        s_coeffs[i] = coeffs[2 * i]

    freqs = np.arange(terms + 1) / period
    return freqs, c_coeffs, s_coeffs

#Load Data
data19 = pd.read_csv('2019data9.csv')
if data19.shape[1] < 2:
    data19 = pd.read_csv('2019data9.csv', sep=';')

data22 = pd.read_csv('2022data9.csv')
if data22.shape[1] < 2:
    data22 = pd.read_csv('2022data9.csv', sep=';')

data19.columns = data19.columns.str.strip()
data22.columns = data22.columns.str.strip()


data19['Date'] = data19['Date'].astype(str).str[:10]
data19['Date'] = pd.to_datetime(data19['Date'], dayfirst=True, errors='coerce')


data22['Date'] = data22['Date and time'].astype(str).str[:10]
data22['Date'] = pd.to_datetime(data22['Date'], dayfirst=True, errors='coerce')


data19 = data19.dropna(subset=['Date'])
data22 = data22.dropna(subset=['Date'])


# Figure 1
data19['Total'] = (data19['Bus pax number total'] + 
                   data19['Tram pax number total'] + 
                   data19['Metro pax number total'])
days_19 = data19['Date'].dt.dayofyear.values
passengers_19 = data19['Total'].values

daily_22 = data22.groupby('Date').size().reset_index(name='Count')
days_22 = daily_22['Date'].dt.dayofyear.values
passengers_22 = daily_22['Count'].values

# We divide by the mean (average) to make them comparable
norm_19 = passengers_19 / np.mean(passengers_19)
norm_22 = passengers_22 / np.mean(passengers_22)

plt.figure(1, figsize=(10, 6))

# Plot Normalized Scatter
plt.scatter(days_19, norm_19, s=10, alpha=0.4, label='2019 (Normalized)')
plt.scatter(days_22, norm_22, s=10, alpha=0.6, label='2022 (Normalized)')

# Calculate Smooth Lines on Normalized Data
freqs, c, s = calculate_fourier(days_19, norm_19)
x_axis = np.arange(1, 366)
y_smooth = 0 * x_axis
for i in range(9):
    term = 2 * 3.14159 * freqs[i] * x_axis
    y_smooth = y_smooth + c[i] * np.cos(term) + s[i] * np.sin(term)
plt.plot(x_axis, y_smooth, 'b-', linewidth=2, label='2019 Trend')

freqs, c, s = calculate_fourier(days_22, norm_22)
y_smooth = 0 * x_axis
for i in range(9):
    term = 2 * 3.14159 * freqs[i] * x_axis
    y_smooth = y_smooth + c[i] * np.cos(term) + s[i] * np.sin(term)
plt.plot(x_axis, y_smooth, 'r-', linewidth=2, label='2022 Trend')

plt.xlabel('Day of Year (1-365)')
plt.ylabel('Relative Activity (1.0 = Average Day)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.title('Normalized Daily Passenger Activity (ID: 24165296)')
plt.text(0.02, 0.95, 'ID: 24165296', transform=plt.gca().transAxes, 
         bbox=dict(facecolor='white', alpha=0.8))

plt.savefig('Figure_1_24165296.png', dpi=300)


# Figure 2
fig, ax1 = plt.subplots(figsize=(8, 6))

data19['Weekday'] = data19['Date'].dt.dayofweek
daily_22['Weekday'] = daily_22['Date'].dt.dayofweek

avg_19 = data19.groupby('Weekday')['Total'].mean()
avg_22 = daily_22.groupby('Weekday')['Count'].mean()

labels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
x = np.arange(7)

# Plot 2019 on the Left Axis (Blue)
bar1 = ax1.bar(x - 0.2, avg_19, width=0.4, label='2019 (Left Scale)', color='tab:blue')
ax1.set_ylabel('2019 Passengers (Millions)', color='tab:blue')
ax1.tick_params(axis='y', labelcolor='tab:blue')

# Create a Second Axis for 2022 (Right Side)
ax2 = ax1.twinx()
bar2 = ax2.bar(x + 0.2, avg_22, width=0.4, label='2022 (Right Scale)', color='tab:orange')
ax2.set_ylabel('2022 Passengers (Sample Count)', color='tab:orange')
ax2.tick_params(axis='y', labelcolor='tab:orange')

# Combined Legend
bars = [bar1, bar2]
labs = [b.get_label() for b in bars]
ax1.legend(bars, labs, loc='upper right')

plt.title('Weekly Variation (ID: 24165296)')
plt.xticks(x, labels)
plt.text(0.02, 0.95, 'ID: 24165296', transform=ax1.transAxes,
         bbox=dict(facecolor='white', alpha=0.8))

plt.savefig('Figure_2_24165296.png', dpi=300)


# Figure 3
plt.figure(3, figsize=(8, 6))
metro_data = data22[data22['Mode'] == 'Metro']

x_val = metro_data['Distance'].values
y_val = metro_data['Price'].values

# Fit a line
m, b = np.polyfit(x_val, y_val, 1)

plt.scatter(x_val, y_val, alpha=0.5, color='green')
plt.plot(x_val, m * x_val + b, 'r-', linewidth=2)

plt.xlabel('Distance (km)')
plt.ylabel('Price (Euro)')
plt.title('Metro Price vs Length (ID: 24165296)')
plt.grid(True, linestyle='--', alpha=0.5)

equation = 'y = ' + str(round(m, 2)) + 'x + ' + str(round(b, 2))
plt.text(0.05, 0.8, equation, transform=plt.gca().transAxes, fontsize=12,
         bbox=dict(facecolor='white', alpha=0.8))
plt.text(0.02, 0.95, 'ID: 24165296', transform=plt.gca().transAxes,
         bbox=dict(facecolor='white', alpha=0.8))

plt.savefig('Figure_3_24165296.png', dpi=300)


# Figure 4
plt.figure(4, figsize=(8, 6))

# 2019 Percentages
total_19 = data19['Total'].sum()
bus_19 = data19['Bus pax number total'].sum() / total_19 * 100
tram_19 = data19['Tram pax number total'].sum() / total_19 * 100
metro_19 = data19['Metro pax number total'].sum() / total_19 * 100
per_19 = [bus_19, tram_19, metro_19]

# 2022 Percentages
counts = data22['Mode'].value_counts()
total_22 = len(data22)
bus_22 = counts['Bus'] / total_22 * 100
tram_22 = counts['Tram'] / total_22 * 100
metro_22 = counts['Metro'] / total_22 * 100
per_22 = [bus_22, tram_22, metro_22]

labels = ['Bus', 'Tram', 'Metro']
plt.bar(np.arange(3) - 0.2, per_19, width=0.4, label='2019')
plt.bar(np.arange(3) + 0.2, per_22, width=0.4, label='2022')
plt.xticks(np.arange(3), labels)
plt.ylabel('Percentage (%)')
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.title('Mode Share Percentage (ID: 24165296)')
plt.text(0.02, 0.95, 'ID: 24165296', transform=plt.gca().transAxes,
         bbox=dict(facecolor='white', alpha=0.8))

plt.savefig('Figure_4_24165296.png', dpi=300)
plt.show()


# X, Y, Z
months = data22['Date'].dt.month
total = len(data22)

spring = len(data22[(months >= 3) & (months <= 5)])
summer = len(data22[(months >= 6) & (months <= 8)])
autumn = len(data22[(months >= 9) & (months <= 11)])

X = (spring / total) * 100
Y = (summer / total) * 100
Z = (autumn / total) * 100

print("X (Spring %):", round(X, 2))
print("Y (Summer %):", round(Y, 2))
print("Z (Autumn %):", round(Z, 2))
