# ------------------------------------

# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/9/29
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime, timedelta
import profile_CALIOP_GC

# -----------------------------------

def read_MERRA2_data(MERRA2_path,year,mon,day,t):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(MERRA2_path + f'resample-MERRA2-{c[0]}{c[1]}{c[2]}-{t}.nc', 'r')
    CLOUD = f["CLOUD"][:]
    OPTDEPTH = f["OPTDEPTH"][:]
    QI = f["QI"][:]
    QL = f["QL"][:]
    TAUCLI = f["TAUCLI"][:]
    TAUCLW = f["TAUCLW"][:]
    DTRAIN = f["DTRAIN"][:]
    OMEGA = f["OMEGA"][:]
    RH = f["RH"][:]
    U = f["U"][:]
    V = f["V"][:]
    DQRCU = f["DQRCU"][:]
    DQRLSAN = f["DQRLSAN"][:]
    REEVAPCN = f["REEVAPCN"][:]
    REEVAPLS = f["REEVAPLS"][:]
    CMFMC = f["CMFMC"][:]
    PFICU = f["PFICU"][:]
    PFILSAN = f["PFILSAN"][:]
    PFLCU = f["PFLCU"][:]
    PFLLSAN = f["PFLLSAN"][:]
    PV = f["PV"][:]
    QV = f["QV"][:]
    T = f["T"][:]

    return CLOUD,OPTDEPTH,QI,QL,TAUCLI,TAUCLW,DTRAIN,OMEGA,RH,U,V,DQRCU,DQRLSAN,REEVAPCN,REEVAPLS,CMFMC,PFICU,PFILSAN,PFLCU,PFLLSAN,PV,QV,T

def MERRA2_all_day(year,t,MERRA2_path):
    start_date = datetime(year, 1, 1)
    end_date = datetime(year, 12, 31)
    delta = timedelta(days=1)

    CLOUD = []
    OPTDEPTH = []
    QI = []
    QL = []
    TAUCLI = []
    TAUCLW = []
    DTRAIN = []
    OMEGA = []
    RH = []
    U = []
    V = []
    DQRCU = []
    DQRLSAN = []
    REEVAPCN = []
    REEVAPLS = []
    CMFMC = []
    PFICU = []
    PFILSAN = []
    PFLCU = []
    PFLLSAN = []
    PV = []
    QV = []
    T = []

    date = start_date

    while date <= end_date:
        try:
            CLOUD_new,OPTDEPTH_new,QI_new,QL_new,TAUCLI_new,TAUCLW_new,DTRAIN_new,OMEGA_new,RH_new,U_new,V_new,DQRCU_new,DQRLSAN_new,REEVAPCN_new,REEVAPLS_new,CMFMC_new,PFICU_new,PFILSAN_new,PFLCU_new,PFLLSAN_new,PV_new,QV_new,T_new = read_MERRA2_data(MERRA2_path,date.year, date.month, date.day,t)



input_path = '/data2/jjxiong/GC/xiaodong-2019/'
CALIOP_PATH = '/data2/jjxiong/CAL_resample/'
year = 2019
t = 'D'

ec_gc, ec_cal, al = profile_CALIOP_GC.year_all_daily(year,t,input_path,CALIOP_PATH)
lon,lat,_,_ = profile_CALIOP_GC.read_CALIOP_data(CALIOP_PATH,year,1,1,t)





