import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet

# 1. LOAD DATA
# We load the file exactly as before
df = pd.read_csv('train.csv')

# --- THE FIX IS HERE ---
# We add "format='mixed'" so Python can handle different date styles automatically
# We add "dayfirst=True" because often datasets use DD/MM/YYYY
df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True, format='mixed')

# Group by 'Order Date'
daily_sales = df.groupby('Order Date')['Sales'].sum().reset_index()

# Rename columns for Prophet: 
# We map 'Order Date' -> 'ds'  and  'Sales' -> 'y'
prophet_df = daily_sales.rename(columns={'Order Date': 'ds', 'Sales': 'y'})

# 2. TRAIN THE MODEL
print("Training the model... this might take a few seconds.")
model = Prophet(yearly_seasonality=True, daily_seasonality=False)
model.fit(prophet_df)

# 3. PREDICT THE FUTURE
future = model.make_future_dataframe(periods=365)
forecast = model.predict(future)

# 4. VISUALIZE
print("Generating charts...")

# Chart 1: The Forecast
fig1 = model.plot(forecast)
plt.title("Sales Forecast")
plt.show()

# Chart 2: Trends
fig2 = model.plot_components(forecast)
plt.show()

# 5. EXPORT FOR POWER BI
output_filename = 'forecast_results_for_powerbi.csv'
forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper', 'trend']].to_csv(output_filename, index=False)

print(f"Success! Data exported to {output_filename}")
# Merging the actual data with the forecast for comparison
# I save the 'ds' (date), 'yhat' (prediction), 'trend', and 'seasonalities'
output = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper', 'trend']]

# Save to CSV
output.to_csv('final_forecast_data.csv', index=False)
print("Data exported successfully for Power BI!")