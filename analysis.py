import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import os

# Create directory for plots
if not os.path.exists('plots'):
    os.makedirs('plots')

# Load data
df = pd.read_csv('pakwheels_data.csv')

# --- DATA CLEANING ---
def clean_data(df):
    # Remove index column if exists
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    
    # CC: "1500 cc" or "20.0 kWh" -> numeric
    df['CC'] = df['CC'].str.extract(r'(\d+)').astype(float)
    
    # Km_Driven: "26,755 km" -> 26755
    df['Km_Driven'] = df['Km_Driven'].str.replace(' km', '').str.replace(',', '').str.replace(' ', '').astype(float)
    
    # Prices: Handle potential strings or anomalies
    # Based on preview, prices are floats (e.g., 72.5)
    
    # Model: Year
    df['Model'] = pd.to_numeric(df['Model'], errors='coerce')
    
    # Drop NaNs
    df = df.dropna()
    
    # Feature Engineering: Brand
    df['Brand'] = df['Title'].apply(lambda x: str(x).split()[0] if pd.notnull(x) else 'Unknown')
    
    # Feature Engineering: Car Age
    df['Car_Age'] = 2026 - df['Model']
    
    return df

df = clean_data(df)

# --- EDA ---
print("Basic Stats:")
print(df.describe())

# Price Distribution
plt.figure(figsize=(10, 6))
sns.histplot(df['prices'], bins=50, kde=True, color='royalblue')
plt.title('Distribution of Car Prices (in Lacs)')
plt.xlabel('Price (Lacs)')
plt.savefig('plots/price_dist.png')

# Correlation Analysis
plt.figure(figsize=(12, 8))
# Only numeric for correlation
numeric_df = df.select_dtypes(include=[np.number])
corr = numeric_df.corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix')
plt.savefig('plots/correlation.png')

# Brand Wise Pricing
plt.figure(figsize=(12, 6))
top_brands = df['Brand'].value_counts().head(10).index
sns.boxplot(x='Brand', y='prices', hue='Brand', data=df[df['Brand'].isin(top_brands)], palette='viridis', legend=False)
plt.title('Top 10 Brands vs Price')
plt.xticks(rotation=45)
plt.savefig('plots/brand_price.png')

# --- MACHINE LEARNING ---
# Encoding categorical variables
le_engine = LabelEncoder()
df['Engine_type_enc'] = le_engine.fit_transform(df['Engine_type'])

le_trans = LabelEncoder()
df['Transmission_enc'] = le_trans.fit_transform(df['Transmission'])

le_brand = LabelEncoder()
df['Brand_enc'] = le_brand.fit_transform(df['Brand'])

# Features and Target
X = df[['Model', 'CC', 'Km_Driven', 'Engine_type_enc', 'Transmission_enc', 'Brand_enc', 'Car_Age']]
y = df['prices']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(f"MAE: {mean_absolute_error(y_test, y_pred)}")
print(f"R2 Score: {r2_score(y_test, y_pred)}")

# Feature Importance
feature_importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(10, 6))
sns.barplot(x=feature_importance.values, y=feature_importance.index, palette='magma')
plt.title('Feature Importance for Price Prediction')
plt.savefig('plots/feature_importance.png')

# Save predictions for future trend analysis
df_trends = df.groupby('Model')['prices'].mean().reset_index()
plt.figure(figsize=(10, 6))
sns.lineplot(x='Model', y='prices', data=df_trends, marker='o')
plt.title('Average Price Trend by Model Year')
plt.savefig('plots/price_trend.png')

print("Analysis Complete. Plots saved in 'plots' folder.")
