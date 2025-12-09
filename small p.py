import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ======================================================
# Student ID: 24165296
# ======================================================

def calculate_fourier(days, passengers, terms=8):
    # 1. Setup the math for the year
    period = 365
    omega = 2 * 3.14159 / period

    # 2. Build the matrix of sin and cos waves
    matrix_list = [np.ones(len(days))]
    
    for k in range(1, terms + 1):
        matrix_list.append(np.cos(k * omega * days))
        matrix_list.append(np.sin(k * omega * days))

    # 3. Find the best fit
    a_matrix = np.column_stack(matrix_list)
    coeffs = np.linalg.lstsq(a_matrix, passengers, rcond=None)[0]

    # 4. Save coefficients to use later
    c_coeffs = np.zeros(terms + 1)
    s_coeffs = np.zeros(terms + 1)
    c_coeffs[0] = coeffs[0]
    
    for i in range(1, terms + 1):
        c_coeffs[i] = coeffs[2 * i - 1]
        s_coeffs[i] = coeffs[2 * i]

    freqs = np.arange(terms + 1) / period
    return freqs, c_coeffs, s_coeffs


# ======================================================
# PART 1: LOAD DATA
# ======================================================
# We use a simple check to see if we need a semicolon separator
data19 = pd.read_csv('2019data9.csv')
if data19.shape[1] < 2:
    data19 = pd.read_csv('2019data9.csv', sep=';')

data22 = pd.read_csv('2022data9.csv')
if data22.shape[1] < 2:
    data22 = pd.read_csv('2022data9.csv', sep=';')

# Remove hidden spaces from column names
data19.columns = data19.columns.str.strip()
data22.columns = data22.columns.str.strip()


# ======================================================
# PART 2: CLEAN DATES
# ======================================================
# Take only the first 10 characters (YYYY-MM-DD)
data19['Date'] = data19['Date'].astype(str).str[:10]
data19['Date'] = pd.to_datetime(data19['Date'], dayfirst=True, errors='coerce')

# Check which column name 2022 uses
if 'Date and time' in data22.columns:
    data22['Date'] = data22['Date and time'].astype(str).str[:10]
else:
    data22['Date'] = data22['Date'].astype(str).str[:10]
    
data22['Date'] = pd.to_datetime(data22['Date'], dayfirst=True, errors='coerce')

# Remove empty rows
data19 = data19.dropna(subset=['Date'])
data22 = data22.dropna(subset=['Date'])


# ======================================================
# PART 3: REMOVE HOLIDAYS
# ======================================================
holidays = [
    '2019-01-01', '2019-04-21', '2019-12-25', '2019-12-26',
    '2022-01-01', '2022-04-17', '2022-12-25', '2022-12-26'
]
# Filter out these days
data19 = data19[~data19['Date'].isin(pd.to_datetime(holidays))]
data22 = data22[~data22['Date'].isin(pd.to_datetime(holidays))]


# ======================================================
# FIGURE 1: DAILY PASSENGERS
# ======================================================
# Prepare 2019 Data (Summing the columns)
data19['Total'] = (data19['Bus pax number total'] + 
                   data19['Tram pax number total'] + 
                   data19['Metro pax number total'])
days_19 = data19['Date'].dt.dayofyear.values
passengers_19 = data19['Total'].values

# Prepare 2022 Data (Counting the rows)
daily_22 = data22.groupby('Date').size().reset_index(name='Count')
days_22 = daily_22['Date'].dt.dayofyear.values
passengers_22 = daily_22['Count'].values

plt.figure(1)
plt.scatter(days_19, passengers_19, s=5, label='2019 Data')
plt.scatter(days_22, passengers_22, s=5, label='2022 Data')

# Calculate and plot smooth line for 2019
freqs, c, s = calculate_fourier(days_19, passengers_19)
x_axis = np.arange(1, 366)
y_smooth = 0 * x_axis
for i in range(9):
    term = 2 * 3.14159 * freqs[i] * x_axis
    y_smooth = y_smooth + c[i] * np.cos(term) + s[i] * np.sin(term)
plt.plot(x_axis, y_smooth, 'b-', linewidth=2, label='2019 Smooth')

# Calculate and plot smooth line for 2022
freqs, c, s = calculate_fourier(days_22, passengers_22)
y_smooth = 0 * x_axis
for i in range(9):
    term = 2 * 3.14159 * freqs[i] * x_axis
    y_smooth = y_smooth + c[i] * np.cos(term) + s[i] * np.sin(term)
plt.plot(x_axis, y_smooth, 'r-', linewidth=2, label='2022 Smooth')

plt.xlabel('Day of Year (1-365)')
plt.ylabel('Passengers')
plt.legend()
plt.title('Daily Passenger Numbers (Student ID: 24165296)')
plt.text(0.02, 0.95, 'ID: 24165296', transform=plt.gca().transAxes)


# ======================================================
# FIGURE 2: WEEKLY AVERAGES
# ======================================================
plt.figure(2)
data19['Weekday'] = data19['Date'].dt.dayofweek
daily_22['Weekday'] = daily_22['Date'].dt.dayofweek

# Calculate means
avg_19 = data19.groupby('Weekday')['Total'].mean()
avg_22 = daily_22.groupby('Weekday')['Count'].mean()

labels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
plt.bar(np.arange(7) - 0.2, avg_19, width=0.4, label='2019')
plt.bar(np.arange(7) + 0.2, avg_22, width=0.4, label='2022')
plt.xticks(np.arange(7), labels)
plt.legend()
plt.title('Weekly Variation (ID: 24165296)')
plt.text(0.02, 0.95, 'ID: 24165296', transform=plt.gca().transAxes)


# ======================================================
# FIGURE 3: METRO REGRESSION
# ======================================================
plt.figure(3)
metro_data = data22[data22['Mode'] == 'Metro']

x_val = metro_data['Distance'].values
y_val = metro_data['Price'].values

# Fit a line
m, b = np.polyfit(x_val, y_val, 1)

plt.scatter(x_val, y_val, alpha=0.5)
plt.plot(x_val, m * x_val + b, 'r-')

plt.xlabel('Distance (km)')
plt.ylabel('Price (Euro)')
plt.title('Metro Price vs Length (ID: 24165296)')
plt.text(0.05, 0.8, 'y = ' + str(round(m, 2)) + 'x + ' + str(round(b, 2)), transform=plt.gca().transAxes)
plt.text(0.02, 0.95, 'ID: 24165296', transform=plt.gca().transAxes)


# ======================================================
# FIGURE 4: MODE SHARE
# ======================================================
plt.figure(4)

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
plt.title('Mode Share Percentage (ID: 24165296)')
plt.text(0.02, 0.95, 'ID: 24165296', transform=plt.gca().transAxes)

plt.show()


# ======================================================
# CALCULATE SEASONS (X, Y, Z)
# ======================================================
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