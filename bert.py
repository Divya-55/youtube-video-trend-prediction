# from transformers import AutoTokenizer

# tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")

# tokenizer.save_pretrained("bert_tokenizer")


import pandas as pd
df = pd.read_csv('data.csv')
# print(df.head())
print(df['trending'].value_counts())






