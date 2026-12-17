# The router's state at window t. Guide: step D1 (about 15 numbers).
#   - drift stats on the history: mean shift, variance ratio, trend slope (recent 24 vs the 24 before)
#   - errors of the 6 experts from window t - H (from the score table, no future data)
#   - one-hot of the previous choice
# TODO
