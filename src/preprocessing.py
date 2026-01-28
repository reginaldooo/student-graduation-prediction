import pandas as pd

def load_and_preprocess(csv_path):
    data = pd.read_csv(csv_path)

    cols_ips = ['IPS_1','IPS_2','IPS_3','IPS_4','IPS_5','IPS_6']
    cols_sks = ['SKS_1','SKS_2','SKS_3','SKS_4','SKS_5','SKS_6']

    for col in cols_ips:
        data[col] = data[col].fillna(data[col].mean()).round(2)

    for col in cols_sks:
        data[col] = data[col].fillna(data[col].mode()[0]).astype(int)

    X = data[cols_ips + cols_sks]
    y = data['STATUS_KELULUSAN']

    return X, y, cols_ips + cols_sks
