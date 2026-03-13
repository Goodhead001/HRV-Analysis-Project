import pandas as pd
import numpy as np
import os


def calculate_HRV_metrics(file_in):

    df = pd.read_csv(file_in)

    filename = os.path.basename(file_in)

    # Create required columns
    df['time_next'] = df['time'].shift(-1)

    df['type_next'] = df['type'].shift(-1)

    df['rr'] = df['time_next'] - df['time']

    df['rr_type'] = df['type'] + df['type_next']

    df['rr_next'] = df['rr'].shift(-1)

    df['diff'] = df['rr_next'] - df['rr']

    df['diff_squared'] = df['diff']**2

    df['rr_next_type'] = df['rr_type'].shift(-1)


    # NN intervals only
    nn_df = df[df['rr_type'] == 'NN'].copy()

    n = len(nn_df)


    if n < 500:

        return {

            'filename': filename,
            'n': n,
            'mean_nn': None,
            'mean_bpm': None,
            'sdnn': None,
            'rmssd': None,
            'pnn20': None,
            'pnn50': None
        }


    mean_nn = round(nn_df['rr'].mean())

    mean_bpm = round((60000 / nn_df['rr'].mean()),1)

    sdnn = round(nn_df['rr'].std(),1)


    # RMSSD calculations
    diff_df = nn_df.dropna(subset=['diff_squared'])

    rmssd = round(np.sqrt(diff_df['diff_squared'].mean()),1)


    # pNN20
    abs_diff = nn_df['diff'].abs()

    pnn20 = round(
        (len(abs_diff[abs_diff > 20]) / len(abs_diff.dropna())) * 100 ,1
    )


    # pNN50
    pnn50 = round(
        (len(abs_diff[abs_diff > 50]) / len(abs_diff.dropna())) * 100 ,1
    )


    return {

        'filename': filename,
        'n': n,
        'mean_nn': mean_nn,
        'mean_bpm': mean_bpm,
        'sdnn': sdnn,
        'rmssd': rmssd,
        'pnn20': pnn20,
        'pnn50': pnn50
    }



def process_HRV_files(file_list_in, file_out):

    results = []

    for file in file_list_in:

        try:

            metrics = calculate_HRV_metrics(file)

            results.append(metrics)

        except FileNotFoundError:

            print(f"Missing file: {file}")

            continue


    if len(results) == 0:
        print("No valid files processed")
        return


    results_df = pd.DataFrame(results)

    results_df = results_df[[
        'filename',
        'mean_nn',
        'mean_bpm',
        'sdnn',
        'rmssd',
        'pnn20',
        'pnn50'
    ]]


    results_df.to_csv(file_out,index=False)

    print("Processing complete")