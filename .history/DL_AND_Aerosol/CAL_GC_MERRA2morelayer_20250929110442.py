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
            CLOUD_new = np.transpose(CLOUD_new,(2,1,0))
            OPTDEPTH_new = np.transpose(OPTDEPTH_new,(2,1,0))
            QI_new = np.transpose(QI_new,(2,1,0))
            QL_new = np.transpose(QL_new,(2,1,0))
            TAUCLI_new = np.transpose(TAUCLI_new,(2,1,0))
            TAUCLW_new = np.transpose(TAUCLW_new,(2,1,0))
            DTRAIN_new = np.transpose(DTRAIN_new,(2,1,0))
            OMEGA_new = np.transpose(OMEGA_new,(2,1,0))
            RH_new = np.transpose(RH_new,(2,1,0))
            U_new = np.transpose(U_new,(2,1,0))
            V_new = np.transpose(V_new,(2,1,0))
            DQRCU_new = np.transpose(DQRCU_new,(2,1,0))
            DQRLSAN_new = np.transpose(DQRLSAN_new,(2,1,0))
            REEVAPCN_new = np.transpose(REEVAPCN_new,(2,1,0))
            REEVAPLS_new = np.transpose(REEVAPLS_new,(2,1,0))
            CMFMC_new = np.transpose(CMFMC_new,(2,1,0))
            PFICU_new = np.transpose(PFICU_new,(2,1,0))
            PFILSAN_new = np.transpose(PFILSAN_new,(2,1,0))
            PFLCU_new = np.transpose(PFLCU_new,(2,1,0))
            PFLLSAN_new = np.transpose(PFLLSAN_new,(2,1,0))
            PV_new = np.transpose(PV_new,(2,1,0))
            QV_new = np.transpose(QV_new,(2,1,0))
            T_new = np.transpose(T_new,(2,1,0))


input_path = '/data2/jjxiong/GC/xiaodong-2019/'
CALIOP_PATH = '/data2/jjxiong/CAL_resample/'
year = 2019
t = 'D'

ec_gc, ec_cal, al = profile_CALIOP_GC.year_all_daily(year,t,input_path,CALIOP_PATH)
lon,lat,_,_ = profile_CALIOP_GC.read_CALIOP_data(CALIOP_PATH,year,1,1,t)





