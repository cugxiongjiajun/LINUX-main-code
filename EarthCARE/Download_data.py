import requests
from bs4 import BeautifulSoup
import os
import time
import re
from urllib.parse import urljoin

# ================= 配置区域 (已根据你的信息填写) =================

# 1. 你的 Cookie 字符串
COOKIE_STR = "JSESSIONID=F88087F88AA86F8490AC6A239BF1C9C0; _saml_idp=ZW9pYW0taWRwLmVvLmVzYS5pbnQ%3D; _shibsession_64656661756c7468747470733a2f2f65632d706467732d64697373656d696e6174696f6e322e656f2e6573612e696e742f73686962626f6c657468=_3d2fd1dc377ca66100b9625a4f27ac23"

# 2. 基础 URL
BASE_URL = "https://ec-pdgs-dissemination2.eo.esa.int/oads/access/collection/EarthCAREL2Validated/tree"
PRODUCT_TYPE = "ATL_AER_2A"

# 3. 保存路径
SAVE_DIR = "/data3/jjxiong/ESA_A_PRO"

# 4. 下载任务清单
# 格式: ("Baseline", Year, [月份列表])
TASKS = [
    # 任务1: BB 的 2025年 10月, 11月
    ("BB", 2025, [10, 11]),
    
    # 任务2: BC 的 2025年 11月, 12月
    ("BC", 2025, [11, 12]),
    
    # 任务3: BC 的 2026年 所有月份 (1-12)
    ("BC", 2026, [1]) 
]

# ==============================================================

# 创建会话
session = requests.Session()
headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Cookie': COOKIE_STR
}
session.headers.update(headers)

def get_filename_from_cd(cd):
    """从 Content-Disposition 头中提取文件名"""
    if not cd:
        return None
    fname = re.findall('filename="?([^"]+)"?', cd)
    if len(fname) == 0:
        return None
    return fname[0]

def download_file(file_url, save_folder):
    """下载单个文件，自动处理文件名"""
    try:
        print(f"  准备下载: {file_url} ...")
        # stream=True 允许我们在下载主体之前读取 header
        with session.get(file_url, stream=True) as r:
            if r.status_code != 200:
                print(f"  [Error] 下载链接失效 (Status {r.status_code})")
                return

            # 尝试从 Header 获取真实文件名
            filename = get_filename_from_cd(r.headers.get('Content-Disposition'))
            
            # 如果 Header 里没文件名，尝试从 URL 获取，最后兜底用 default.zip
            if not filename:
                filename = file_url.split('/')[-1]
                if not filename.lower().endswith('.zip'):
                    filename = f"unknown_{int(time.time())}.zip"

            local_path = os.path.join(save_folder, filename)

            # 检查文件是否已存在
            if os.path.exists(local_path):
                print(f"  [跳过] 文件已存在: {filename}")
                return

            # 开始下载
            print(f"  正在下载 -> {filename}")
            with open(local_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=1024*1024): # 1MB chunks
                    if chunk:
                        f.write(chunk)
            print("  下载完成。")
            
    except Exception as e:
        print(f"  [异常] 下载出错: {e}")

def process_day_page(day_url, baseline, year, month, day):
    """处理'天'的页面，寻找 'Download Product' 链接"""
    try:
        response = session.get(day_url)
        if response.status_code != 200:
            return

        soup = BeautifulSoup(response.text, 'html.parser')
        
        # 根据截图，我们需要找到 text 为 "Download Product" 的链接
        # 页面结构通常是: <div>Filename.ZIP</div> ... <a href="...">Download Product</a>
        download_links = soup.find_all('a', string=re.compile(r"Download Product", re.I))
        
        if not download_links:
            print(f"  在 {day}日 中未找到可下载的产品。")
            return

        # 创建该日期的保存目录 (例如: /data3/.../BB/2025/11/01)
        # 如果你想把所有文件堆在月份文件夹，可以去掉 str(day)
        day_save_dir = os.path.join(SAVE_DIR, baseline, str(year), f"{month:02d}", day)
        os.makedirs(day_save_dir, exist_ok=True)

        print(f"  发现 {len(download_links)} 个文件，准备下载...")

        for link in download_links:
            href = link.get('href')
            if href:
                # 拼接完整下载链接
                full_download_url = urljoin(day_url, href)
                download_file(full_download_url, day_save_dir)

    except Exception as e:
        print(f"  处理日期页面出错: {e}")

def process_month_page(baseline, year, month):
    """处理'月'的页面，获取所有的'天'"""
    # 构造月份页面的 URL
    # 结构: BASE/Product/Baseline/Year/Month
    month_str = f"{month:02d}"
    # 这是一个 URL 拼接，确保没有多余的斜杠
    current_url = f"{BASE_URL}/{PRODUCT_TYPE}/{baseline}/{year}/{month_str}"
    
    print(f"\n正在检查: {baseline} - {year}年{month_str}月 | URL: {current_url}")
    
    try:
        response = session.get(current_url)
        if response.status_code == 404:
            print("  目录不存在 (可能是未来时间或无数据)。")
            return
        if response.status_code != 200:
            print(f"  无法访问 (Status {response.status_code})。")
            return

        soup = BeautifulSoup(response.text, 'html.parser')
        
        # 寻找所有代表“天”的链接
        # 特征：通常是数字 (01, 02...) 或者是目录链接
        links = soup.find_all('a')
        
        days_found = []
        for link in links:
            text = link.text.strip()
            href = link.get('href')
            
            # 过滤逻辑：只要是 2位数字 的链接，我们就认为是“天”
            # 同时也排除掉 Parent Directory
            if text.isdigit() and len(text) == 2:
                days_found.append((text, href))
        
        if not days_found:
            print("  该月份下没有找到日期目录。")
            return

        print(f"  找到 {len(days_found)} 个日期目录，开始处理...")
        
        for day_text, day_href in days_found:
            # 构造天的 URL
            # href 可能是相对路径 "01/" 也可能是绝对路径
            day_full_url = urljoin(current_url + "/", day_href)
            process_day_page(day_full_url, baseline, year, month, day_text)
            
            # 稍微休眠，防止请求过快
            time.sleep(0.5)

    except Exception as e:
        print(f"处理月份出错: {e}")

if __name__ == "__main__":
    if not os.path.exists(SAVE_DIR):
        try:
            os.makedirs(SAVE_DIR)
        except Exception as e:
            print(f"错误: 无法创建目录 {SAVE_DIR}: {e}")
            exit()

    print("=== 开始批量下载任务 ===")
    for baseline, year, months in TASKS:
        for month in months:
            process_month_page(baseline, year, month)
    
    print("\n=== 所有任务已完成 ===")