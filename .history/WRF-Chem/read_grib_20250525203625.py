


import pygrib

grbs = pygrib.open('/data3/jjxiong/WRF-Chem/data/fnl_2012/fnl_20120629_06_00.grib2')

for grb in grbs:
    print(f"{grb.name} | shortName: {grb.shortName} | level: {grb.level} | units: {grb.units}")