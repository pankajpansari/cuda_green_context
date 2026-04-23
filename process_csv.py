import sys
import pandas as pd

df = pd.read_csv(sys.argv[1], skiprows = 2)
# Metric Value often comes in as a string with thousands separators ("1,234,567")
# or locale formatting. Clean before summing.
df["Metric Value"] = (
    df["Metric Value"]
    .astype(str)
    .str.replace(",", "", regex=False)
    .astype(float)
)

total_l1_req_bytes = df.loc[
    df["Metric Name"] == "l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum",
    "Metric Value"
].sum()

total_l2_read_hits_sectors = df.loc[
    df["Metric Name"] == "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum",
    "Metric Value"
].sum()

total_l2_read_hits_bytes = total_l2_read_hits_sectors * 32  # sectors → bytes

print(f"L1 requested bytes (all kernels): {total_l1_req_bytes/1e6:.2f} MB")
print(f"L2 read hit bytes  (all kernels): {total_l2_read_hits_bytes/1e6:.2f} MB")
