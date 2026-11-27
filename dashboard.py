import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pandas", "numpy", "matplotlib", "seaborn", "openpyxl", "requests", "ipython"])

import io
import zipfile
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 5)
pd.set_option("display.max_columns", None)


url = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
response = requests.get(url, timeout=120)
response.raise_for_status()

with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
    excel_name = next(name for name in archive.namelist() if name.lower().endswith(".xlsx"))
    with archive.open(excel_name) as file:
        df = pd.read_excel(file)

df.columns = [str(col).strip() for col in df.columns]
print("Dataset shape:", df.shape)
display(df.head())
print("\nColumn data types:")
display(df.dtypes.to_frame("Data type"))
print("\nMissing values:")
display(df.isna().sum().to_frame("Missing count"))

original_rows = len(df)

duplicate_count = int(df.duplicated().sum())
df = df.drop_duplicates().copy()

df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")

not_cancelled = ~df["InvoiceNo"].str.upper().str.startswith("C", na=False)
df = df[not_cancelled]
df = df.dropna(subset=["Description", "InvoiceDate", "Quantity", "UnitPrice", "Country"])
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()


def iqr_limits(series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr

qty_low, qty_high = iqr_limits(df["Quantity"])
price_low, price_high = iqr_limits(df["UnitPrice"])

outlier_mask = (
    (df["Quantity"] < qty_low) | (df["Quantity"] > qty_high) |
    (df["UnitPrice"] < price_low) | (df["UnitPrice"] > price_high)
)
df["OutlierFlag"] = outlier_mask
outlier_count = int(outlier_mask.sum())

df["Revenue"] = df["Quantity"] * df["UnitPrice"]
df["Month"] = df["InvoiceDate"].dt.to_period("M").dt.to_timestamp()

print(f"Original transaction lines: {original_rows:,}")
print(f"Exact duplicate lines removed: {duplicate_count:,}")
print(f"Valid sales lines retained: {len(df):,}")
print(f"Valid sales lines flagged as IQR outliers (retained): {outlier_count:,}")
print(f"Rows with missing CustomerID retained: {df["CustomerID"].isna().sum():,}")
print(f"Rows removed during cleaning: {original_rows - len(df):,}")
print("\nCleaned data preview:")
display(df.head())

total_revenue = df["Revenue"].sum()
number_of_invoices = df["InvoiceNo"].nunique()
number_of_products = df["StockCode"].nunique()
number_of_countries = df["Country"].nunique()
number_of_customers = df["CustomerID"].nunique()

summary = pd.DataFrame({
    "Metric": ["Total revenue (£)", "Unique invoices", "Unique products", "Countries", "Identifiable customers", "Clean sales lines"],
    "Value": [total_revenue, number_of_invoices, number_of_products, number_of_countries, number_of_customers, len(df)]
})
display(summary)


monthly_revenue = df.groupby("Month")["Revenue"].sum().sort_index()
top_products = df.groupby("Description")["Revenue"].sum().nlargest(10).sort_values()
top_countries = df.groupby("Country")["Revenue"].sum().nlargest(10).sort_values()
invoice_values = df.groupby("InvoiceNo")["Revenue"].sum()
scatter_sample = df.sample(n=min(5000, len(df)), random_state=42)

fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle("E-commerce Product Sales Dashboard", fontsize=20, fontweight="bold")

ax = axes[0, 0]
ax.plot(monthly_revenue.index, monthly_revenue.values, marker="o", linewidth=2)
ax.set_title("1. Monthly Revenue Trend")
ax.set_xlabel("Month")
ax.set_ylabel("Revenue (£)")
ax.tick_params(axis="x", rotation=45)
peak_month = monthly_revenue.idxmax()
ax.text(0.02, -0.34,
        f"Takeaway: Highest revenue was in {peak_month:%B %Y} (£{monthly_revenue.max():,.0f}).",
        transform=ax.transAxes, fontsize=9, wrap=True)

ax = axes[0, 1]
ax.barh(top_products.index, top_products.values)
ax.set_title("2. Top 10 Products by Revenue")
ax.set_xlabel("Revenue (£)")
ax.set_ylabel("Product")
product_name = top_products.index[-1]
ax.text(0.02, -0.34,
        f"Takeaway: {product_name} is the top-revenue product (£{top_products.iloc[-1]:,.0f}).",
        transform=ax.transAxes, fontsize=9, wrap=True)

ax = axes[0, 2]
ax.barh(top_countries.index, top_countries.values)
ax.set_title("3. Top 10 Countries by Revenue")
ax.set_xlabel("Revenue (£)")
ax.set_ylabel("Country")
country_name = top_countries.index[-1]
ax.text(0.02, -0.34,
        f"Takeaway: {country_name} is the top-revenue country (£{top_countries.iloc[-1]:,.0f}).",
        transform=ax.transAxes, fontsize=9, wrap=True)

ax = axes[1, 0]
positive_invoice_values = invoice_values[invoice_values > 0]
bins = np.logspace(np.log10(positive_invoice_values.min()),
                   np.log10(positive_invoice_values.max()), 35)
ax.hist(positive_invoice_values, bins=bins, edgecolor="white")
ax.set_xscale("log")
ax.set_title("4. Invoice Revenue Distribution")
ax.set_xlabel("Invoice revenue (£, log scale)")
ax.set_ylabel("Number of invoices")
median_invoice = invoice_values.median()
mean_invoice = invoice_values.mean()
ax.text(0.02, -0.34,
        f"Takeaway: Median invoice revenue is £{median_invoice:,.2f}; mean is £{mean_invoice:,.2f}.",
        transform=ax.transAxes, fontsize=9, wrap=True)

ax = axes[1, 1]
ax.scatter(scatter_sample["UnitPrice"], scatter_sample["Quantity"], alpha=0.25, s=12)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_title("5. Quantity vs Unit Price (5,000-line sample maximum)")
ax.set_xlabel("Unit price (£, log scale)")
ax.set_ylabel("Quantity (log scale)")
spearman_corr = df[["Quantity", "UnitPrice"]].corr(method="spearman").iloc[0, 1]
ax.text(0.02, -0.34,
        f"Takeaway: Spearman correlation is {spearman_corr:.2f}; this is an association, not proof of causation.",
        transform=ax.transAxes, fontsize=9, wrap=True)

ax = axes[1, 2]
ax.axis("off")
kpi_text = (
    "KEY METRICS\n\n"
    f"Revenue\n£{total_revenue:,.0f}\n\n"
    f"Invoices\n{number_of_invoices:,}\n\n"
    f"Products\n{number_of_products:,}\n\n"
    f"Countries\n{number_of_countries:,}"
)
ax.text(0.08, 0.92, kpi_text, va="top", fontsize=16,
        bbox=dict(boxstyle="round,pad=0.8", facecolor="#eef3fb", edgecolor="#9aacc8"))

plt.tight_layout(rect=[0, 0.02, 1, 0.96])
plt.show()


print(f"1. Monthly trend: Revenue was highest in {peak_month:%B %Y} (£{monthly_revenue.max():,.2f}).")
print(f"2. Product ranking: {product_name} generated the highest revenue (£{top_products.iloc[-1]:,.2f}).")
print(f"3. Country ranking: {country_name} generated the highest revenue (£{top_countries.iloc[-1]:,.2f}).")
print(f"4. Invoice values: Median invoice value was £{median_invoice:,.2f}; mean invoice value was £{mean_invoice:,.2f}.")
print(f"5. Quantity and price: Spearman correlation was {spearman_corr:.3f}; this describes association only.")

