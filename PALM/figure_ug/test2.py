
import matplotlib.pyplot as plt
from netCDF4 import Dataset
import numpy as np
import netCDF4 as nc
import pandas as pd

data = Dataset('/data2/jjxiong/PALM/palm/current_version_new5/JOBS/chem_wuhan2_2/INPUT/chem_wuhan2_2_chemistry')

#a = data['nspecies'][:]
b = data['emission_name'][0]
#c = data['emission_index'][:]
d = data['emission_values'][1,0,:,:,0]
#e = data['time'][:]
#f = data['timestamp'][:][1,:]
#print(a)
print(b)
#print(c)
print(np.max(d),np.min(d))
#print(e)
#print(f)

