# Run every expert on every window and save the errors. Guide: Phase C (C1).
# Output: results/tables/{dataset}_{H}_{split}_{seed}.npy with shape [n_windows, 6] (MSE)
#         and the same for MAE. Also save the test predictions.
# All experts use the SAME windows: the 96-step history, the shorter ones take the last 24/48.
# TODO
