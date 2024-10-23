from netCDF4 import Dataset
from wrf import getvar, ll_to_xy
import numpy as np

a = np.random.rand(2, 3, 3)
b = np.random.rand(3, 3)
c = np.repeat(b[np.newaxis,:,:],a.shape[0],axis=0)

print(b,c.shape,c)
print('hhh',c[:,0,0])