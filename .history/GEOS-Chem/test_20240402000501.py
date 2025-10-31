import PseudoNetCDF as pnc

input_path = "/home/whdong/GCADJ_v35n_GEMS/runs/OptData/"
input_file = "gctm.gdt.01"
gcfile = pnc.pncopen(input_path + input_file,format='bpch')
print(gcfile)