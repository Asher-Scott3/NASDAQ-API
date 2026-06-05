#!/usr/bin/env python
# coding: utf-8

# I started by importing the usual suspects: requests, json, pandas, matplotlib, and seaborn. I also have a local config.py file where I stashed my Nasdaq Data Link API key. After loading the key, I built the API URL for the MER/F1 datatable and set qopts.per_page to 10 000 to grab as many rows as possible. A quick requests.get() with the parameters and a .json() gave me a nested JSON response. I extracted the data array and the column names from the datatable key, then built a DataFrame. The reportdate column got coerced to datetime right away.

# In[2]:


import requests #pythons way of saying "hey, wee're gonna be working with an api"
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import config # mympersonal config.py file 


# In[3]:


API_KEY = config.api_key 
print("API key loaded succesfully")


# In[50]:


api_url = 'https://data.nasdaq.com/api/v3/datatables/MER/F1.json' #using MER/F1 datatables

parameters = { 
    'api_key': API_KEY,
    'qopts.per_page': 10000 
}

json_data = requests.get(api_url, params=parameters).json() 


# In[54]:


data = json_data['datatable']['data']

columns =  [col['name'] for col in json_data['datatable']['columns']]

df = pd.DataFrame(data, columns=columns)
df['reportdate'] = pd.to_datetime(df['reportdate'], errors='coerce')
df.head()


# In[56]:


df.info()


# In[60]:


#data cleaning
necessary_columns = ['reportid', 'reportdate', 'reporttype', 'amount', 'longname', 'country', 'region', 'indicator', 'statement']
df = df[necessary_columns]
df.head()


# In[62]:


country_mapping = {
   'USA': 'United States of America',
   'DEU': 'Germany',
   'JPN': 'Japan',
   'CYM': 'Cayman Islands',
   'BHS': 'Bahamas',
   'IRL': 'Ireland',
   'IND': 'India',
   'AUS': 'Australia',
   'CAN': 'Canada',
   'BRA': 'Brazil',
   'IDN': 'Indonesia',
   'ISR': 'Israel',
   'FIN': 'Finland',
   'CHE': 'Switzerland',
   'KOR': 'South Korea',
   'GBR': 'United Kingdom',
   'FRA': 'France',
   'CHL': 'Chile',
   'BEL': 'Belgium',
   'ITA': 'Italy',
   'HKG': 'Hong Kong',
   'DNK': 'Denmark',
   'ESP': 'Spain'
}

df['country'] = df['country'].replace(country_mapping)

df.head()


# The raw DataFrame had 32 columns, most of which I didn’t need. I kept only reportid, reportdate, reporttype, amount, longname, country, region, indicator, and statement. That slimmed things down a lot.
# 
# Next, I mapped the three‑letter country codes to full names (e.g., DEU → Germany, USA → United States of America). I used a dictionary and df['country'].replace(). Pandas threw a SettingWithCopyWarning – that’s just a heads‑up that I was working on a slice. I ignored it for now because the mapping worked fine. Then I renamed the columns to cleaner names: report_id, report_date, report_type

# In[66]:


df.columns = ['report_id', 'report_date', 'report_type', 'amount', 'company_name', 'country', 'region', 'indicator', 'statement']
df


# In[68]:


df['country'].value_counts()


# I ran df['indicator'].value_counts() to see what I was dealing with. The most common indicator was plain EBITDA (291 rows), followed closely by EBITDA Margin (289 rows). That told me profitability metrics are well represented. I also saw things like Total Debt to Equity, Current Ratio, Cash and Equivalents – a mix of profitability, leverage, and liquidity.

# In[70]:


df['indicator'].value_counts()


# I created a filtered DataFrame with only indicator == 'EBITDA Margin'. A quick .describe() showed some extreme values: the mean was ‑353% because of huge negative outliers like Immutep Ltd (‑86k%). That clearly messes with any visualisation.
# 
# I looked at the sorted values and saw Immutep had the three worst numbers. So I dropped that company entirely. After that, the stats looked much more reasonable: mean around 18.2%, median 17.3%, and a narrower spread (std 13.2).

# In[72]:


filtered_df = df[df['indicator'] == 'EBITDA Margin'].copy()
filtered_df.head()


# In[74]:


filtered_df.describe()


# In[78]:


filtered_df.sort_values(by='amount')


# In[80]:


filtered_df = filtered_df[filtered_df['company_name'] != 'Immutep Ltd']
filtered_df.describe()


# I plotted a histogram of the cleaned EBITDA Margin values. Most companies cluster between 10% and 30%, with a long tail on the negative side but nothing crazy. The distribution is roughly bell‑shaped but a bit right‑skewed.

# In[82]:


plt.figure(figsize=(10, 6))
plt.hist(filtered_df['amount'], bins=30, edgecolor='black')
plt.xlabel('EBITDA Margin (%)')
plt.ylabel('Number of Companies')
plt.title('Distribution of EBITDA Margin Across Companies')
plt.show()


# I used a boxplot to compare EBITDA Margins across countries. The US has the highest median (around 28%) and a pretty tight interquartile range. Some smaller countries (like the Bahamas) have wide boxes and lots of outliers, probably due to fewer observations. 

# In[88]:


plt.figure(figsize=(12, 6))
sns.boxplot(data=filtered_df, x='country', y='amount')
plt.xlabel('Country')
plt.ylabel('EBITDA Margin (%)')
plt.title('EBITDA Margin Distribution by Country')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()


# I grouped the data by report_date and took the mean EBITDA Margin for each quarter. Then I plotted the raw series (faded, thin line) and overlaid a 3‑period rolling average (thicker line) to smooth out the noise. The smoothed line shows a gentle upward drift from 2011 to 2015, though the raw data jumps around a bit.

# In[94]:


time_trend = filtered_df.groupby('report_date')['amount'].mean()

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(time_trend.index, time_trend.values, alpha=0.3, label='Original', linewidth=1)
smoothed = time_trend.rolling(window=3).mean()
ax.plot(smoothed.index, smoothed.values, label='3-Period Moving Average', linewidth=2)

ax.set_xlabel('Report Date')
ax.set_ylabel('Average EBITDA Margin (%)')
ax.set_title('EBITDA Margin Time Trend with Moving Average')
ax.legend()
plt.tight_layout()
plt.show()


# I tried EBITDA Margin vs Net Margin first, but their histograms looked nearly identical – both are profitability ratios, so that makes sense. To get a real difference, I switched to EBITDA Margin vs Total Debt to Equity. The former is a bounded percentage, the latter is an unbounded leverage ratio. The histograms are completely different shapes: one peaks around 15‑20%, the other has a long right tail.

# In[120]:


indicator1 = 'EBITDA Margin'
indicator2 = 'Total Debt to Equity'

df1 = df[df['indicator'] == indicator1].copy()
df2 = df[df['indicator'] == indicator2].copy()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].hist(df1['amount'], bins=30, edgecolor='black', alpha=0.7, color='skyblue')
axes[0].set_title(f'Distribution of {indicator1}')
axes[0].set_xlabel('Value (%)')
axes[0].set_ylabel('Frequency')

axes[1].hist(df2['amount'], bins=30, edgecolor='black', alpha=0.7, color='salmon')
axes[1].set_title(f'Distribution of {indicator2}')
axes[1].set_xlabel('Ratio')
plt.tight_layout()
plt.show()


# For the second comparison, I switched to Current Ratio vs EBITDA Margin. Current Ratio measures short‑term liquidity, while EBITDA Margin is a profitability metric. Their distributions looked completely different: Current Ratio was heavily right‑skewed, with most values between 0.5 and 3.0 and a long tail above 10. EBITDA Margin, by contrast, was roughly bell‑shaped, peaking around 15‑20% and rarely exceeding 50%. The takeaway is that liquidity ratios like Current Ratio vary widely across companies depending on their business model, while profitability ratios like EBITDA Margin tend to cluster more tightly around industry norms. This makes cross‑category comparisons far more informative than pitting two similar profitability metrics against each other.

# In[122]:


indicator1 = 'Current Ratio'
indicator2 = 'EBITDA Margin'

df1 = df[df['indicator'] == indicator1].copy()
df2 = df[df['indicator'] == indicator2].copy()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].hist(df1['amount'].dropna(), bins=30, edgecolor='black', alpha=0.7, color='green')
axes[0].set_title(f'Distribution of {indicator1}')
axes[0].set_xlabel('Ratio')
axes[0].set_ylabel('Frequency')

axes[1].hist(df2['amount'].dropna(), bins=30, edgecolor='black', alpha=0.7, color='purple')
axes[1].set_title(f'Distribution of {indicator2}')
axes[1].set_xlabel('Value (%)')
plt.tight_layout()
plt.show()


# First, I grouped the data by report_date and took the mean EBITDA Margin for each quarter. Then I plotted the raw series (faded, thin line) and overlaid a 3‑period rolling average (thicker line) to smooth out the noise. The smoothed line shows a gentle upward drift from 2011 to 2015, though the raw data jumps around a bit.
# 
# The major implication is that despite quarterly volatility, average EBITDA margins across the sample trended modestly upward from 2011 to 2015, suggesting a gradual improvement in operational profitability over that period. The 3‑period moving average smooths out the quarter‑to‑quarter noise and reveals this underlying positive drift, which could reflect broader post‑recession recovery or margin expansion within the industries represented.

# In[106]:


country_name = 'United States of America'  

country_df = filtered_df[filtered_df['country'] == country_name].copy()
print(f"Data for {country_name}:")
print(country_df.describe())

time_trend_country = country_df.groupby('report_date')['amount'].mean()

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(time_trend_country.index, time_trend_country.values, marker='o', linestyle='-', linewidth=1, markersize=4)
ax.set_xlabel('Report Date')
ax.set_ylabel('Average EBITDA Margin (%)')
ax.set_title(f'EBITDA Margin Trend – {country_name}')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# First, I pulled a clean list of all unique company names from my dataset using df['company_name'].unique().tolist(). Printing that list gave me 25 companies across finance, tech, pharma, and telecom – a solid mix for side‑by‑side comparisons. Having this list made it easy to pick specific firms without worrying about typos or case sensitivity.

# In[134]:


company_list = df['company_name'].unique().tolist()
company_list


# I pulled a list of unique company names from my dataset, then built compare_companies() to compare any subset over time. Inside, I filter the DataFrame with two conditions – company name in my list AND indicator matches (EBITDA Margin by default) – using the & operator. The function then groups by company and report date, averages duplicate entries, and pivots so each company becomes a column with time as the index. For a test, I picked Apple and Sanofi – tech vs pharma – to see how their EBITDA margins compared.
# 
# Apple averaged 22‑26%, while Sanofi consistently stayed in the 30‑35% range. The takeaway: pharma margins outpaced even a strong tech firm during 2011‑2016, likely due to industry factors like patent protection. Now I can reuse the function for any indicator or company list.

# In[138]:


def compare_companies(company_list, indicator_name='EBITDA Margin'):
    """
    Plots the trend of a given financial indicator for multiple companies over time.
    
    Parameters:
    - company_list: list of company names (strings)
    - indicator_name: the indicator to plot (e.g., 'EBITDA Margin', 'Total Debt to Equity')
    """
    
    comp_data = df[df['company_name'].isin(company_list) & (df['indicator'] == indicator_name)].copy()
    
    if comp_data.empty:
        print("No data found for the given companies or indicator.")
        return
    
    comp_data = comp_data.groupby(['company_name', 'report_date'], as_index=False)['amount'].mean()
    
    pivot = comp_data.pivot(index='report_date', columns='company_name', values='amount')
    
    pivot.plot(figsize=(12, 6), marker='o', linestyle='-', linewidth=1.5, markersize=4)
    plt.xlabel('Report Date')
    plt.ylabel(f'{indicator_name} (%)')
    plt.title(f'{indicator_name} Comparison Over Time')
    plt.grid(True, alpha=0.3)
    plt.legend(title='Company', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()

compare_companies(['Apple Inc', 'Deutsche Bank AG', 'Sanofi'], 'EBITDA Margin')


# I built an interactive search tool that lets me type part of a company name and see matching results from my dataset. The function interactive_company_search() uses a case‑insensitive substring match to find all companies containing whatever I type. It lists the unique matches, then automatically shows EBITDA Margin stats (count, mean, quartiles, etc.) for the first one. If I type gibberish or nothing, it just fails gracefully with a helpful message instead of crashing. It's a quick way to explore the data without constantly writing new filter code.

# In[140]:


def interactive_company_search():
    try:
        search = input("Enter a company name (or part of it): ").strip()
        if not search:
            print("No input provided.")
            return
       
        results = df[df['company_name'].str.contains(search, case=False, na=False)]
        if results.empty:
            print(f"No companies found matching '{search}'.")
        else:
            unique_companies = results['company_name'].unique()
            print(f"Found {len(unique_companies)} company(ies):")
            for name in unique_companies:
                print(f"  - {name}")
            
            first_company = unique_companies[0]
            ebitda_data = results[(results['indicator'] == 'EBITDA Margin') & (results['company_name'] == first_company)]
            if not ebitda_data.empty:
                print(f"\nEBITDA Margin stats for {first_company}:")
                print(ebitda_data['amount'].describe())
    except Exception as e:
        print(f"An error occurred: {e}")

interactive_company_search()

