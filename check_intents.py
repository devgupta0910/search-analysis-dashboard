import pandas as pd

# Load data
prod_df = pd.read_csv('/Users/d0g0pdx/Downloads/search_eval__data_with_issue_bucket__cqc__intent_classification__ndcg.csv')

# Check unique values in intent_buckets
print("=== UNIQUE INTENT BUCKET VALUES ===")
print(f"Total rows: {len(prod_df)}")
print(f"\nUnique intent_buckets values (top 30):")
intent_counts = prod_df['intent_buckets'].value_counts()
for val, count in intent_counts.head(30).items():
    print(f"  {count:6,} | {val}")

print(f"\n... Total unique values: {prod_df['intent_buckets'].nunique()}")

# Check if any contain "Multi" 
print("\n=== VALUES CONTAINING 'Multi' ===")
multi_values = [v for v in prod_df['intent_buckets'].dropna().unique() if 'Multi' in str(v)]
for v in multi_values[:20]:
    count = (prod_df['intent_buckets'] == v).sum()
    print(f"  {count:6,} | {v}")

print(f"\nTotal Multi-Attribute variants: {len(multi_values)}")




