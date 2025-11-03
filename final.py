# -*- coding: utf-8 -*-
import os, cv2, numpy as np, shutil, pickle, threading, time, re, unicodedata
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

# ==============================
# 0. TIỆN ÍCH ẢNH & HASH
# ==============================
def dhash(img_bgr, hs=8):
    """Perceptual difference hash (dHash) 64-bit"""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    r = cv2.resize(g, (hs+1, hs))  # (w, h)
    diff = r[:, 1:] > r[:, :-1]
    return np.packbits(diff).tobytes()  # 64-bit (8*8)

def hamming(a: bytes, b: bytes) -> int:
    return sum(bin(x ^ y).count('1') for x, y in zip(a, b))

def imread_ok(p):
    img = cv2.imread(p, cv2.IMREAD_COLOR)
    return img if img is not None else None

def strip_accents(s: str) -> str:
    return ''.join(ch for ch in unicodedata.normalize('NFD', s)
                   if unicodedata.category(ch) != 'Mn').lower()

# ==============================================================================
# 1. TIỀN XỬ LÝ MỚI - CHỈ TIỀN XỬ LÝ KHÔNG CHIA DỮ LIỆU
# ==============================================================================
class DataPreprocessor:
    """
    Thực hiện tiền xử lý và lọc trùng lặp, không chia train/test
    """
    def __init__(self, target_size=(128, 128)):
        self.target_size = target_size
        self.processed_dir = "processed_images"
        self.duplicates = {}
        
    def read_image(self, image_path):
        """Đọc ảnh sử dụng OpenCV (trả về None nếu lỗi)"""
        try:
            img = cv2.imread(image_path, cv2.IMREAD_COLOR) 
            if img is None: 
                raise Exception("Ảnh không thể đọc (có thể bị hỏng).")
            return img
        except Exception:
            return None
    
    def preprocess_single_image(self, image_path):
        """Thực hiện chuỗi tiền xử lý cho một ảnh"""
        try:
            # 1. Đọc ảnh (BGR)
            img = self.read_image(image_path)
            if img is None: 
                return {'success': False}
            
            # 2. Resize chuẩn hóa (giữ nguyên BGR để tương thích với code cũ)
            img_resized = cv2.resize(img, self.target_size)
            
            return {
                'processed_bgr': img_resized, # Giữ ảnh BGR để tương thích
                'success': True
            }
        except Exception as e:
            return {'success': False}

    def find_duplicate_images(self, image_paths, hash_size=8):
        """Tìm ảnh trùng lặp sử dụng Differential Hash"""
        print("\n🔍 BẮT ĐẦU LỌC: Tìm kiếm ảnh trùng lặp...")
        hashes = {}
        duplicates = {}
        
        for img_path in tqdm(image_paths, desc="Tìm trùng"):
            try:
                img = self.read_image(img_path)
                if img is None: continue
                
                # Tính Differential Hash
                img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                img_resized = cv2.resize(img_gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
                diff = img_resized[:, 1:] > img_resized[:, :-1]
                image_hash = np.packbits(diff).tobytes() 
                
                if image_hash in hashes:
                    if image_hash not in duplicates:
                        duplicates[image_hash] = [hashes[image_hash]]
                    duplicates[image_hash].append(img_path)
                else:
                    hashes[image_hash] = img_path
            except Exception:
                continue
                
        self.duplicates = duplicates
        total_duplicates = sum(len(v) - 1 for v in duplicates.values())
        print(f"✅ HOÀN THÀNH HASHING. Tổng số bản sao: {total_duplicates} ảnh.")
        return total_duplicates

    def process_images(self, paths):
        """Xử lý và lưu ảnh đã tiền xử lý, loại bỏ trùng lặp"""
        # Tìm ảnh trùng lặp
        total_duplicates = self.find_duplicate_images(paths)
        
        # Tạo tập ảnh duy nhất (loại bỏ bản sao)
        duplicate_set = set()
        for hash_val, img_list in self.duplicates.items():
            if len(img_list) > 1:
                duplicate_set.update(img_list[1:])
        
        unique_images = [p for p in paths if p not in duplicate_set]
        print(f"Sau lọc trùng: {len(unique_images)} ảnh (loại {len(duplicate_set)} bản sao)")
        
        # Tạo thư mục output
        if os.path.exists(self.processed_dir):
            shutil.rmtree(self.processed_dir)
        os.makedirs(self.processed_dir)
        
        # Xử lý và lưu ảnh
        print("💾 LƯU ẢNH ĐÃ XỬ LÝ...")
        success_count = 0
        for img_path in tqdm(unique_images, desc="Xử lý ảnh"):
            try:
                result = self.preprocess_single_image(img_path)
                if result['success']:
                    output_path = os.path.join(self.processed_dir, os.path.basename(img_path))
                    # Lưu ảnh đã xử lý (giữ nguyên BGR)
                    cv2.imwrite(output_path, result['processed_bgr'])
                    success_count += 1
            except Exception:
                continue
        
        print(f"✅ HOÀN THÀNH TIỀN XỬ LÝ: {success_count}/{len(unique_images)} ảnh")
        
        return success_count

    def run(self, source_dir):
        """Chạy toàn bộ quá trình tiền xử lý"""
        if not os.path.isdir(source_dir):
            print(f"Dataset không tồn tại: {source_dir}")
            return 0
            
        # Lấy danh sách ảnh
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
        all_image_paths = [
            os.path.join(source_dir, f) for f in os.listdir(source_dir)
            if f.lower().endswith(image_extensions)
        ]
        
        if not all_image_paths:
            print(f"Không tìm thấy ảnh trong: {source_dir}")
            return 0
            
        print(f"ĐÃ TẢI: {len(all_image_paths)} ảnh từ dataset")
        
        # Chạy tiền xử lý
        return self.process_images(all_image_paths)

# ==============================================================================
# 2. TRÍCH XUẤT ĐẶC TRƯNG
# ==============================================================================
class FeatureExtractor:
    @staticmethod
    def lbp(gray):
        h, w = gray.shape
        if h < 3 or w < 3: return np.zeros(64, dtype=np.float32)
        lbp_map = np.zeros((h-2, w-2), np.uint8)
        neigh = [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]
        for i in range(1, h-1):
            for j in range(1, w-1):
                center = gray[i,j]
                pat = 0
                for b,(dx,dy) in enumerate(neigh):
                    if gray[i+dx, j+dy] >= center:
                        pat |= (1 << (7-b))
                lbp_map[i-1, j-1] = pat
        hist, _ = np.histogram(lbp_map.ravel(), bins=64, range=(0,256))
        hist = hist.astype(np.float32)
        s = hist.sum()
        if s: hist /= s
        return hist

    @staticmethod
    def color(bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lower = np.array([0, 20, 20], dtype=np.uint8)
        upper = np.array([180, 255, 230], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        masked = cv2.bitwise_and(hsv, hsv, mask=mask)
        h_hist = cv2.calcHist([masked],[0],mask,[8],[0,180])
        s_hist = cv2.calcHist([masked],[1],mask,[8],[0,256])
        v_hist = cv2.calcHist([masked],[2],mask,[8],[0,256])
        h_hist = cv2.normalize(h_hist, None).flatten().astype(np.float32)
        s_hist = cv2.normalize(s_hist, None).flatten().astype(np.float32)
        v_hist = cv2.normalize(v_hist, None).flatten().astype(np.float32)
        return np.concatenate([h_hist, s_hist, v_hist])

    @staticmethod
    def _quick_grabcut(bgr):
        h, w = bgr.shape[:2]
        if h < 30 or w < 30:
            return np.ones((h, w), np.uint8)*255
        rect = (int(0.08*w), int(0.08*h), int(0.84*w), int(0.84*h))
        mask = np.zeros((h, w), np.uint8)
        bgd, fgd = np.zeros((1,65), np.float64), np.zeros((1,65), np.float64)
        try:
            cv2.grabCut(bgr, mask, rect, bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
            fg = np.where((mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD), 255, 0).astype('uint8')
            if fg.sum() < 0.08*h*w:
                rect = (int(0.02*w), int(0.02*h), int(0.96*w), int(0.96*h))
                mask[:] = 0
                cv2.grabCut(bgr, mask, rect, bgd, fgd, 1, cv2.GC_INIT_WITH_RECT)
                fg = np.where((mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD), 255, 0).astype('uint8')
            return fg
        except Exception:
            return np.ones((h, w), np.uint8)*255

    @staticmethod
    def _color_ratios(bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        fg  = FeatureExtractor._quick_grabcut(bgr)
        h = hsv[:,:,0].astype(np.float32) / 180.0
        s = hsv[:,:,1].astype(np.float32) / 255.0
        v = hsv[:,:,2].astype(np.float32) / 255.0
        m = (fg == 255)

        def ratio(mask):
            tot = float(m.sum()) + 1e-7
            return float((mask & m).sum()) / tot

        white = ratio((s < 0.22) & (v > 0.72))
        black = ratio(v < 0.18)
        gray  = ratio((s < 0.22) & (v >= 0.25) & (v <= 0.70))
        ginger= ratio((h >= 10/180.0) & (h < 50/180.0) & (s >= 0.35) & (v >= 0.25) & (v <= 0.95))
        red   = ratio(((h < 10/180.0) | (h >= 170/180.0)) & (s >= 0.35) & (v >= 0.25))
        green = ratio((h >= 50/180.0) & (h < 90/180.0) & (s >= 0.35) & (v >= 0.25))
        cyan  = ratio((h >= 90/180.0) & (h < 110/180.0) & (s >= 0.35) & (v >= 0.25))
        blue  = ratio((h >= 100/180.0)& (h < 140/180.0) & (s >= 0.35) & (v >= 0.25))
        purple= ratio((h >= 140/180.0)& (h < 170/180.0) & (s >= 0.35) & (v >= 0.25))

        return {
            'white':white,'black':black,'gray':gray,'ginger':ginger,'red':red,
            'green':green,'cyan':cyan,'blue':blue,'purple':purple
        }

    def extract(self, dir_path, save_path=None):
        vec = {}
        files = [os.path.join(dir_path, f) for f in os.listdir(dir_path)
                 if f.lower().endswith(('.jpg','.jpeg','.png','.bmp'))]
        for p in tqdm(files, desc=os.path.basename(dir_path)):
            img = imread_ok(p)
            if img is None: continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            col = self.color(img)
            ratios = self._color_ratios(img)
            vec[p] = {
                'lbp':   self.lbp(gray),
                'color': col,
                'stats': {'ratios': ratios},
                'file':  os.path.basename(p),
                'dhash': dhash(img)
            }
        if save_path:
            with open(save_path, 'wb') as f:
                pickle.dump(vec, f)
        return vec

    def build(self, data_dir):
        """Chỉ xây dựng một tập dữ liệu duy nhất"""
        self.data_vec = self.extract(data_dir, 'data_features.pkl')
        return len(self.data_vec)

# ==============================================================================
# 3. HỆ THỐNG TÌM KIẾM
# ==============================================================================
class CatImageSearchSystem:
    COLOR_KEYWORDS = {
        'đen'  : ['đen','den','black'],
        'trắng': ['trắng','trang','white','bach'],
        'xám'  : ['xám','xam','ghi','gray','grey','khoi','tro'],
        'cam'  : ['cam','hung','ginger','vang','orange','vang dam','vang cam'],
        'đỏ'   : ['đỏ','do','red','hong','pink'],
        'xanh' : ['xanh','green','blue','cyan','ngoc','duong','la'],
        'tím'  : ['tim','purple','magenta'],
        'tam thể':['tam the','calico','tortoiseshell']
    }
    TEXTURE_KEYWORDS = {
        'sọc' : ['sọc','soc','vằn','van','kẻ','ke','tabby','muop','striped'],
        'đốm' : ['đốm','dom','chấm','hoa van','spotted','calico','tortoiseshell'],
        'mịn' : ['mịn','min','mượt','tron','solid','don sac']
    }

    def __init__(self, data_pkl='data_features.pkl', w_lbp=0.6, w_col=0.4):
        self.vec = {}
        
        if os.path.exists(data_pkl):
            try:
                with open(data_pkl, 'rb') as f:
                    self.vec = pickle.load(f)
            except Exception as e:
                print(f"Lỗi khi load {data_pkl}: {e}")
                self.vec = {}
        
        self.w_lbp, self.w_col = float(w_lbp), float(w_col)
        self.desc = {p: self.gen_desc(p, d) for p, d in self.vec.items()}
        
        self.hash_index = {}
        for p, d in self.vec.items():
            if 'dhash' in d:
                self.hash_index.setdefault(d['dhash'], []).append(p)
            else:
                try:
                    img = imread_ok(p)
                    if img is not None:
                        new_dhash = dhash(img)
                        d['dhash'] = new_dhash
                        self.hash_index.setdefault(new_dhash, []).append(p)
                        print(f"Đã tính lại dhash cho: {os.path.basename(p)}")
                except Exception as e:
                    print(f"Không thể tính dhash cho {p}: {e}")

    @staticmethod
    def cos(a, b):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return float(np.dot(a,b)/(na*nb)) if na and nb else 0.0

    def combine(self, lbp, color):
        ln = lbp / (np.linalg.norm(lbp) + 1e-7)
        cn = color / (np.linalg.norm(color) + 1e-7)
        return np.concatenate([self.w_lbp*ln, self.w_col*cn]).astype(np.float32)

    def gen_desc(self, p, d):
        r = d.get('stats', {}).get('ratios', {})
        order = [('ginger','cam/vàng'), ('white','trắng'), ('black','đen'),
                 ('gray','xám'), ('blue','xanh dương'), ('green','xanh lá'),
                 ('red','đỏ'), ('purple','tím'), ('cyan','xanh ngọc')]
        name = 'không rõ'; best = -1.0
        for k, vn in order:
            if r.get(k, 0.0) > best:
                best = r.get(k, 0.0); name = vn
        std_lbp = float(np.std(d['lbp']))
        tex = "mịn" if std_lbp <= 0.015 else ("có hoa văn" if std_lbp <= 0.03 else "phức tạp")
        return f"Mèo {name} {tex}"

    @staticmethod
    def _texture_score(std_lbp, want):
        if not want: return 0.5
        if want in ('sọc','đốm'):
            return 1.0 if std_lbp > 0.02 else 0.2
        if want == 'mịn':
            return 1.0 if std_lbp < 0.015 else 0.3
        return 0.5

    def _parse_description(self, txt: str):
        norm = strip_accents(txt.strip())
        colors = []
        for cname, kws in self.COLOR_KEYWORDS.items():
            if any(strip_accents(k) in norm for k in kws): colors.append(cname)

        texture = None
        for tname, kws in self.TEXTURE_KEYWORDS.items():
            if any(strip_accents(k) in norm for k in kws): texture = tname; break

        bright = sat = None
        if 'rat toi' in norm: bright = 0
        elif 'toi' in norm:   bright = 1
        elif 'rat sang' in norm or 'choi' in norm: bright = 6
        elif 'sang' in norm:  bright = 4
        if 'rat nhat' in norm: sat = 0
        elif 'nhat' in norm:   sat = 1
        elif 'dam' in norm:    sat = 4

        if 'vàng' in colors and 'cam' not in colors:
            colors.append('cam')

        return {'colors': colors, 'texture': texture,
                'brightness': bright, 'saturation': sat}

    def _constraints(self, parsed):
        cons = {}
        for c in parsed['colors']:
            if c == 'trắng': cons['white'] = 0.30
            elif c == 'đen': cons['black'] = 0.25
            elif c == 'xám': cons['gray']  = 0.25
            elif c == 'cam': cons['ginger']= 0.28
            elif c == 'đỏ' : cons['red']   = 0.25
            elif c == 'xanh': cons['blue'] = 0.22
            elif c == 'tím' : cons['purple']=0.22
            elif c == 'tam thể':
                cons['ginger'] = max(cons.get('ginger',0), 0.20)
                cons['white']  = max(cons.get('white',0),  0.18)
                cons['black']  = max(cons.get('black',0),  0.15)
                cons['__tricolor__'] = True
        return cons

    def _filter_candidates(self, cons, relax=0.0):
        cand = []
        for p, d in self.vec.items():
            r = d.get('stats', {}).get('ratios', {})
            ok = True
            for k, th in cons.items():
                if k.startswith('__'): continue
                if r.get(k,0.0) + 1e-6 < max(th - relax, 0.0):
                    ok = False; break
            if ok and cons.get('__tricolor__'):
                if not (r.get('ginger',0)>=max(cons['ginger']-relax,0) and
                        r.get('white',0) >=max(cons['white'] -relax,0) and
                        r.get('black',0) >=max(cons['black'] -relax,0)):
                    ok = False
            if ok: cand.append(p)
        return cand

    def _strict_color_gate(self, ratios: dict, colors: list) -> bool:
        if not colors:
            return True

        THRESH = {
            'đen':   {'min': {'black': 0.50}, 'max': {'white': 0.10, 'ginger': 0.08, 'gray': 0.22}},
            'trắng': {'min': {'white': 0.55}, 'max': {'black': 0.06, 'ginger': 0.06, 'gray': 0.18}},
            'xám':   {'min': {'gray':  0.45}, 'max': {'ginger': 0.08, 'red': 0.12, 'white': 0.28}},
            'cam':   {'min': {'ginger':0.50}, 'max': {'black': 0.12, 'white': 0.25, 'gray': 0.18}},
            'đỏ':    {'min': {'red':   0.45}, 'max': {'white': 0.25, 'black': 0.18, 'ginger': 0.16}},
            'xanh':  {'min_any': [('blue',0.40),('green',0.40),('cyan',0.38),('purple',0.35)],
                      'max': {'ginger':0.08, 'white':0.28, 'black':0.18}},
            'tím':   {'min': {'purple':0.38}, 'max': {'white':0.25,'black':0.18,'ginger':0.10}},
            'tam thể': {'min': {'ginger':0.20,'white':0.18,'black':0.15}}
        }

        if 'tam thể' in colors:
            cfg = THRESH['tam thể']
            return all(ratios.get(k, 0) >= v for k, v in cfg['min'].items())

        c = colors[0]
        cfg = THRESH.get(c, {})

        for k, v in cfg.get('min', {}).items():
            if ratios.get(k, 0.0) < v:
                return False

        if 'min_any' in cfg:
            if not any(ratios.get(k, 0.0) >= v for k, v in cfg['min_any']):
                return False

        for k, v in cfg.get('max', {}).items():
            if ratios.get(k, 0.0) > v:
                return False

        sorted_pairs = sorted(ratios.items(), key=lambda x: x[1], reverse=True)
        top1 = sorted_pairs[0][1] if sorted_pairs else 0.0
        top2 = sorted_pairs[1][1] if len(sorted_pairs) > 1 else 0.0
        purity = top1 / (top1 + top2 + 1e-7)

        purity_min = 0.70 if c in ('trắng', 'đen', 'cam') else 0.65
        if purity < purity_min:
            return False

        if c == 'trắng':
            nonwhite = sum(ratios.get(k, 0.0) for k in
                           ['black', 'ginger', 'gray', 'red', 'purple', 'blue', 'green', 'cyan'])
            if nonwhite > 0.22:
                return False

        return True

    def _conflict_penalty(self, ratios: dict, colors: list) -> float:
        if not colors:
            return 0.0

        SOFT_MAX = {
            'đen'  : {'ginger': 0.06, 'white': 0.12, 'gray': 0.20},
            'trắng': {'black' : 0.05, 'ginger': 0.06, 'gray': 0.20},
            'xám'  : {'ginger': 0.06, 'red'  : 0.12, 'white': 0.28},
            'cam'  : {'black' : 0.12, 'white': 0.22, 'gray': 0.18},
            'đỏ'   : {'black' : 0.16, 'white': 0.24, 'ginger': 0.14},
            'xanh' : {'ginger': 0.08, 'white': 0.26, 'black': 0.18},
            'tím'  : {'white' : 0.24, 'black': 0.18, 'ginger': 0.10}
        }

        if 'tam thể' in colors:
            return 0.0

        cfg = SOFT_MAX.get(colors[0], {})
        pen = 0.0
        for k, mx in cfg.items():
            over = ratios.get(k, 0.0) - mx
            if over > 0:
                pen += 1.2 * over
        return float(min(1.0, pen))

    def _dominant_color_gate(self, ratios: dict, colors: list) -> bool:
        if not colors or not ratios:
            return True

        dominant = max(ratios, key=ratios.get)
        val = ratios[dominant]

        mapping = {
            'đen'   : 'black',
            'trắng' : 'white',
            'xám'   : 'gray',
            'cam'   : 'ginger',
            'đỏ'    : 'red',
            'xanh'  : ['blue', 'green', 'cyan', 'purple'],
            'tím'   : 'purple',
            'tam thể': ['ginger', 'white', 'black']
        }

        if 'tam thể' in colors:
            c = sum(1 for k in mapping['tam thể'] if ratios.get(k, 0) >= 0.15)
            return c >= 2

        key = colors[0]
        valid = mapping.get(key, [])
        valid = valid if isinstance(valid, list) else [valid]

        base_ok = (dominant in valid and val >= (0.45 if key in ('trắng', 'đen', 'cam') else 0.35))
        if not base_ok:
            return False

        if key == 'trắng':
            return ratios.get('black', 0) <= 0.06
        if key == 'đen':
            return ratios.get('white', 0) <= 0.10 and ratios.get('ginger', 0) <= 0.08

        return True

    def linear_search(self, query_vec, k):
        sims = []
        for p, d in self.vec.items():
            db_vec = self.combine(d['lbp'], d['color'])
            sim = self.cos(query_vec, db_vec)
            sims.append((p, sim, d['lbp'], d['color'], db_vec))
        sims.sort(key=lambda x: x[1], reverse=True)
        return sims[:k]

    def try_exact_match(self, q_img):
        qh = dhash(q_img)
        candidates = []
        for h in self.hash_index.keys():
            if hamming(qh, h) <= 1:
                candidates.extend(self.hash_index[h])
        return list(set(candidates))

    def search_img(self, path, k=5):
        img = imread_ok(path)
        if img is None: return None
        exact = self.try_exact_match(img)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lbp = FeatureExtractor.lbp(gray)
        color = FeatureExtractor.color(img)
        q = self.combine(lbp, color)
        t0 = time.time()
        res = self.linear_search(q, k)
        if exact:
            top = []
            for p in exact[:k]:
                d = self.vec[p]
                top.append((p, 1.0, d['lbp'], d['color'], self.combine(d['lbp'], d['color'])))
            used = {p for p,_s,_l,_c,_ in top}
            for r in res:
                if r[0] not in used:
                    top.append(r)
                if len(top) >= k: break
            res = top[:k]
        return {'type':'img','qpath':path,'time':time.time()-t0,'res':res, 'query_vec': q}

    def search_txt(self, txt, k=6):
        txt = txt.strip()
        if not txt: return None
        parsed = self._parse_description(txt)
        cons   = self._constraints(parsed)

        relax = 0.0
        cand = self._filter_candidates(cons, relax)
        while len(cand) < max(8, k*2) and relax < 0.10:
            relax += 0.02
            cand = self._filter_candidates(cons, relax)
        if not cand:
            cand = list(self.vec.keys())

        strict = []
        for p in cand:
            r = self.vec[p]['stats']['ratios']
            if self._strict_color_gate(r, parsed['colors']) and self._dominant_color_gate(r, parsed['colors']):
                strict.append(p)
        if len(strict) >= max(k, 4):
            cand = strict

        def color_target():
            hue_target = np.ones(8, np.float32)/8
            map_bin={'đỏ':0,'cam':2,'xanh':5,'tím':6}
            for c in parsed['colors']:
                if c in map_bin:
                    b=map_bin[c]
                    tmp=np.zeros(8,np.float32)
                    for i in range(8):
                        d=min(abs(i-b),8-abs(i-b))
                        tmp[i]=np.exp(-(d*d)/(2*0.8*0.8))
                    hue_target=tmp/(tmp.sum()+1e-7); break
            s=np.ones(8,np.float32)/8
            v=np.ones(8,np.float32)/8
            return np.concatenate([hue_target,s,v]).astype(np.float32)
        tar=color_target()

        W_TONE=0.8
        W_HSV=0.08
        W_TEX=0.07
        W_KW=0.05

        kws = re.findall(r'\w+', strip_accents(txt))
        scores=[]
        for p in cand:
            d=self.vec[p]
            r=d['stats']['ratios']
            col_sim=self.cos(tar, d['color']/(np.linalg.norm(d['color'])+1e-7))

            tone=0.0
            if 'trắng' in parsed['colors']: tone=r.get('white',0)
            elif 'đen' in parsed['colors']: tone=r.get('black',0)
            elif 'xám' in parsed['colors']: tone=r.get('gray',0)
            elif 'cam' in parsed['colors']: tone=r.get('ginger',0)
            elif 'đỏ' in parsed['colors']: tone=r.get('red',0)
            elif 'xanh' in parsed['colors']:
                tone=max(r.get('blue',0),r.get('green',0),r.get('cyan',0),r.get('purple',0))
            elif 'tím' in parsed['colors']: tone=r.get('purple',0)
            elif 'tam thể' in parsed['colors']:
                tone=min(r.get('ginger',0),r.get('white',0),r.get('black',0)) + 0.25*(r.get('ginger',0)+r.get('white',0)+r.get('black',0))

            std_lbp=float(np.std(d['lbp']))
            tex=self._texture_score(std_lbp, parsed['texture'])

            desc=strip_accents(self.desc.get(p,''))+" "+strip_accents(os.path.basename(p))
            kwscore=(sum(1.0 if w in desc else 0.4 for w in kws)/len(kws)) if kws else 0.5

            conflict=self._conflict_penalty(r, parsed['colors'])

            score=W_TONE*tone + W_HSV*col_sim + W_TEX*tex + W_KW*kwscore - conflict
            score=float(np.clip(score,0.0,1.0))
            scores.append((p,score,d['lbp'],d['color'],self.desc[p], self.combine(d['lbp'], d['color'])))
        scores.sort(key=lambda x:x[1],reverse=True)
        return {'type':'txt','qtxt':txt,'time':0.01,'res':scores[:k]}

# ==============================================================================
# 4. GIAO DIỆN ĐẦY ĐỦ
# ==============================================================================
class CatSearchGUI:
    def __init__(self, root, sys):
        self.root, self.sys = root, sys
        self.qpath = None
        root.title("Hệ Thống Tìm Kiếm Ảnh Mèo")
        root.geometry("1400x900")
        root.configure(bg='#f8f9fa')
        self.build_ui()

    def build_ui(self):
        tk.Label(self.root, text="HỆ THỐNG TÌM KIẾM ẢNH MÈO - ẢNH & MÔ TẢ",
                 font=('Arial',14,'bold'), bg='#2c3e50', fg='white').pack(fill=tk.X, pady=5)
        main = tk.Frame(self.root, bg='#f8f9fa'); main.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        left = tk.Frame(main, bg='#ecf0f1', width=340); left.pack(side=tk.LEFT, fill=tk.Y, padx=(0,10))
        left.pack_propagate(False)

        img_sec = tk.LabelFrame(left, text="TÌM KIẾM BẰNG ẢNH", bg='#ecf0f1', fg='#2c3e50')
        img_sec.pack(fill=tk.X, pady=5)
        tk.Button(img_sec, text="CHỌN ẢNH", command=self.sel_img,
                  bg='#3498db', fg='white', font=('Arial',10,'bold')).pack(pady=3)
        self.prev_frame = tk.Frame(img_sec, bg='#bdc3c7', height=120)
        self.prev_frame.pack(fill=tk.X, pady=3); self.prev_frame.pack_propagate(False)
        self.prev_lbl = tk.Label(self.prev_frame, text="Chưa chọn ảnh\n\nChọn ảnh để tìm",
                                 bg='#bdc3c7', fg='#2c3e50', font=('Arial',9))
        self.prev_lbl.pack(expand=True)

        txt_sec = tk.LabelFrame(left, text="TÌM KIẾM BẰNG MÔ TẢ", bg='#ecf0f1', fg='#2c3e50')
        txt_sec.pack(fill=tk.X, pady=5)
        self.txt_var = tk.StringVar()
        e = tk.Entry(txt_sec, textvariable=self.txt_var, font=('Arial',10))
        e.pack(fill=tk.X, pady=3); e.bind('<Return>', lambda e: self.search_txt())
        tk.Label(txt_sec, text="Gợi ý: mèo trắng | mèo xám | mèo cam | mèo tam thể",
                 font=('Arial',8), bg='#ecf0f1', fg='#7f8c8d').pack()

        set_sec = tk.LabelFrame(left, text="THIẾT LẬP TÌM KIẾM", bg='#ecf0f1', fg='#2c3e50')
        set_sec.pack(fill=tk.X, pady=5)
        f = tk.Frame(set_sec, bg='#ecf0f1'); f.pack(fill=tk.X, pady=3)
        tk.Label(f, text="Số kết quả:", bg='#ecf0f1').pack(side=tk.LEFT)
        self.k_var = tk.StringVar(value="6")
        tk.Spinbox(f, from_=1, to=20, textvariable=self.k_var, width=5).pack(side=tk.LEFT, padx=3)
        self.btn_img = tk.Button(f, text="TÌM BẰNG ẢNH", command=self.search_img,
                                 state=tk.DISABLED, bg='#e67e22', fg='white', font=('Arial',10,'bold'))
        self.btn_img.pack(side=tk.LEFT, padx=2)
        self.btn_txt = tk.Button(f, text="TÌM BẰNG MÔ TẢ", command=self.search_txt,
                                 bg='#9b59b6', fg='white', font=('Arial',10,'bold'))
        self.btn_txt.pack(side=tk.LEFT, padx=2)

        data_sec = tk.LabelFrame(left, text="XEM DỮ LIỆU", bg='#ecf0f1', fg='#2c3e50')
        data_sec.pack(fill=tk.X, pady=5)
        tk.Button(data_sec, text="Xem tập dữ liệu", command=lambda: self.view_dataset('data'),
                  bg='#27ae60', fg='white', font=('Arial',9,'bold')).pack(fill=tk.X, pady=2)

        eval_sec = tk.LabelFrame(left, text="THÔNG TIN HỆ THỐNG", bg='#ecf0f1', fg='#2c3e50')
        eval_sec.pack(fill=tk.X, pady=5)
        data_status = f"Dữ liệu: {len(self.sys.vec)} ảnh"
        tk.Label(eval_sec, text=data_status,
                 font=('Arial',9,'bold'), fg='#27ae60',
                 bg='#ecf0f1').pack()
        self.status = tk.Label(left, text="Sẵn sàng", bg='#ecf0f1', fg='#27ae60',
                               font=('Arial',9), wraplength=300)
        self.status.pack(fill=tk.X, pady=5)
        self.nb = ttk.Notebook(main); self.nb.pack(fill=tk.BOTH, expand=True)
        self.tab_res = tk.Frame(self.nb, bg='white'); self.nb.add(self.tab_res, text="KẾT QUẢ")

    def sel_img(self):
        p = filedialog.askopenfilename(title="Chọn ảnh mèo", filetypes=[("Image", "*.jpg *.jpeg *.png *.bmp")])
        if not p: return
        self.qpath = p
        img = Image.open(p); img.thumbnail((180,120), Image.Resampling.LANCZOS)
        ph = ImageTk.PhotoImage(img)
        self.prev_lbl.configure(image=ph, text="")
        self.prev_lbl.image = ph
        self.btn_img.config(state=tk.NORMAL)
        self.status.configure(text=f"Đã chọn: {os.path.basename(p)}", fg='#27ae60')

    def lock(self):
        self.btn_img.config(state=tk.DISABLED)
        self.btn_txt.config(state=tk.DISABLED)
        self.status.configure(text="Đang xử lý...", fg='#3498db')
        
    def unlock(self):
        self.btn_img.config(state=tk.NORMAL if self.qpath else tk.DISABLED)
        self.btn_txt.config(state=tk.NORMAL)

    def search_img(self):
        if not self.qpath: return
        self.lock()
        threading.Thread(target=self._search_img, daemon=True).start()
        
    def _search_img(self):
        res = self.sys.search_img(self.qpath, int(self.k_var.get()))
        self.root.after(0, lambda: self.show_results(res))
        self.root.after(0, self.unlock)

    def search_txt(self):
        txt = self.txt_var.get().strip()
        if not txt:
            messagebox.showwarning("Cảnh báo", "Vui lòng nhập mô tả!")
            return
        self.lock()
        threading.Thread(target=self._search_txt, args=(txt,), daemon=True).start()
        
    def _search_txt(self, txt):
        res = self.sys.search_txt(txt, int(self.k_var.get()))
        self.root.after(0, lambda: self.show_results(res))
        self.root.after(0, self.unlock)

    def show_results(self, res):
        if not res or not res['res']:
            self.status.configure(text="Không tìm thấy kết quả", fg='#e74c3c')
            return
        
        for w in self.tab_res.winfo_children(): w.destroy()
        
        canvas = tk.Canvas(self.tab_res, bg='white')
        sb = ttk.Scrollbar(self.tab_res, command=canvas.yview)
        frame = tk.Frame(canvas, bg='white')
        canvas.create_window(0,0, window=frame, anchor='nw')
        frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        if res['type'] == 'img':
            qf = tk.Frame(frame, bg='white'); qf.pack(fill=tk.X, pady=10)
            img = Image.open(res['qpath']); img.thumbnail((300,250), Image.Resampling.LANCZOS)
            ph = ImageTk.PhotoImage(img)
            lbl = tk.Label(qf, image=ph, bg='white', cursor='hand2', relief=tk.RAISED, bd=2)
            lbl.image = ph
            lbl.pack(pady=5)
            tk.Label(qf, text="ẢNH TRUY VẤN", font=('Arial',12,'bold'), bg='white').pack()
            lbl.bind("<Button-1>", lambda e: self.open_detail(res['qpath'], 1.0, None, None, "Truy vấn", None, None))
        else:
            desc_frame = tk.Frame(frame, bg='white'); desc_frame.pack(fill=tk.X, pady=10)
            tk.Label(desc_frame, text=f"MÔ TẢ TRUY VẤN: \"{res['qtxt']}\"",
                     font=('Arial',12,'bold'), bg='white').pack()

        results_frame = tk.Frame(frame, bg='white'); results_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        tk.Label(results_frame, text=f"KẾT QUẢ TÌM THẤY ({len(res['res'])} ảnh)",
                 font=('Arial',14,'bold'), bg='white').pack(pady=10)

        grid = tk.Frame(results_frame, bg='white'); grid.pack(fill=tk.BOTH, expand=True, pady=10)
        
        for i, r in enumerate(res['res']):
            row, col = i // 3, i % 3
            
            result_frame = tk.Frame(grid, bg='white', relief=tk.RAISED, bd=2)
            result_frame.grid(row=row, column=col, padx=15, pady=15, sticky='nsew')
            
            sim = r[1]
            percentage = sim * 100  # Chuyển đổi sang phần trăm
            bg = '#d4edda' if sim > 0.7 else '#fff3cd' if sim > 0.5 else '#f8d7da'
            result_frame.configure(bg=bg)
            
            img = Image.open(r[0])
            img.thumbnail((220, 180), Image.Resampling.LANCZOS)
            ph = ImageTk.PhotoImage(img)
            
            img_frame = tk.Frame(result_frame, bg=bg)
            img_frame.pack(pady=10)
            
            lbl = tk.Label(img_frame, image=ph, bg=bg, cursor='hand2')
            lbl.image = ph
            lbl.pack()
            
            info_frame = tk.Frame(result_frame, bg=bg)
            info_frame.pack(pady=5)
            
            # Hiển thị cả số thập phân và phần trăm
            sim_label = tk.Label(info_frame, text=f"Độ tương đồng: {sim:.3f} ({percentage:.1f}%)", 
                                font=('Arial',10,'bold'), bg=bg)
            sim_label.pack()
            
            file_label = tk.Label(info_frame, text=os.path.basename(r[0]), 
                                 font=('Arial',8), bg=bg, fg='#666666')
            file_label.pack()
            
            # Chỉ truyền đường dẫn ảnh và similarity, các tham số khác để None
            lbl.bind("<Button-1>", lambda e, path=r[0], similarity=sim: 
                     self.open_detail(path, similarity, None, None, i+1, None, None))
            result_frame.bind("<Button-1>", lambda e, path=r[0], similarity=sim: 
                     self.open_detail(path, similarity, None, None, i+1, None, None))

        for i in range(3):
            grid.columnconfigure(i, weight=1)
        for i in range((len(res['res']) + 2) // 3):
            grid.rowconfigure(i, weight=1)

        self.status.configure(text=f"Tìm thấy {len(res['res'])} kết quả trong {res['time']:.3f}s",
                              fg='#27ae60')

    def open_detail(self, p, s, lbp, color, rank, db_vec=None, query_vec=None):
        win = tk.Toplevel(self.root)
        percentage = s * 100  # Chuyển đổi sang phần trăm
        win.title(f"PHÂN TÍCH ẢNH: {os.path.basename(p)} | Top {rank} | Cosine: {s:.3f} ({percentage:.1f}%)")
        win.geometry("1400x900")
        win.configure(bg='white')

        header = tk.Label(win, text=f"PHÂN TÍCH ẢNH: {os.path.basename(p)} | Top {rank} | Độ tương đồng Cosine: {s:.3f} ({percentage:.1f}%)",
                          font=('Arial',14,'bold'), bg='#2c3e50', fg='white')
        header.pack(fill=tk.X, pady=(0,10))

        nb = ttk.Notebook(win)
        nb.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)

        # TAB 1: Ảnh & Xử lý cơ bản
        t1 = tk.Frame(nb, bg='white'); nb.add(t1, text="Ảnh & Xử lý cơ bản")

        # Tạo canvas và scrollbar cho tab 1
        canvas1 = tk.Canvas(t1, bg='white')
        scrollbar1 = ttk.Scrollbar(t1, orient=tk.VERTICAL, command=canvas1.yview)
        scrollable_frame1 = tk.Frame(canvas1, bg='white')

        scrollable_frame1.bind("<Configure>", lambda e: canvas1.configure(scrollregion=canvas1.bbox("all")))
        canvas1.create_window((0, 0), window=scrollable_frame1, anchor="nw")
        canvas1.configure(yscrollcommand=scrollbar1.set)

        canvas1.pack(side="left", fill="both", expand=True)
        scrollbar1.pack(side="right", fill="y")

        img_bgr = imread_ok(p)
        if img_bgr is None:
            messagebox.showerror("Lỗi", "Không thể đọc ảnh!"); return

        # Hiển thị ảnh gốc ở giữa
        top_row_frame = tk.Frame(scrollable_frame1, bg='white')
        top_row_frame.pack(fill=tk.X, padx=10, pady=10)

        # Thêm khung trống ở bên trái để căn giữa
        left_spacer = tk.Frame(top_row_frame, bg='white', width=100)  # Điều chỉnh width để căn giữa
        left_spacer.pack(side=tk.LEFT, fill=tk.Y)

        original_frame = tk.LabelFrame(top_row_frame, text="ẢNH GỐC", bg='white', font=('Arial', 12, 'bold'))
        original_frame.pack(side=tk.LEFT, padx=10, pady=10, fill=tk.BOTH, expand=True)

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_pil.thumbnail((400, 300), Image.Resampling.LANCZOS)
        ph_original = ImageTk.PhotoImage(img_pil)
        lbl_original = tk.Label(original_frame, image=ph_original, bg='white')
        lbl_original.image = ph_original
        lbl_original.pack(pady=10)
        tk.Label(original_frame, text=f"Kích thước gốc: {img_bgr.shape[1]} x {img_bgr.shape[0]} pixels", 
                font=('Arial', 10), bg='white').pack()

        # Thêm khung trống ở bên phải để căn giữa
        right_spacer = tk.Frame(top_row_frame, bg='white', width=100)  # Điều chỉnh width để căn giữa
        right_spacer.pack(side=tk.LEFT, fill=tk.Y)

        # Hiển thị các bước tiền xử lý thành hàng ngang
        preprocessing_frame = tk.LabelFrame(scrollable_frame1, text="CÁC BƯỚC TIỀN XỬ LÝ", bg='white', font=('Arial', 12, 'bold'))
        preprocessing_frame.pack(fill=tk.X, padx=10, pady=10)

        # Tạo khung để xếp các ảnh tiền xử lý thành hàng ngang
        image_row = tk.Frame(preprocessing_frame, bg='white')
        image_row.pack(fill=tk.X, pady=10)

        # Tiền xử lý ảnh
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_enhanced = clahe.apply(img_gray)

        h, w = img_gray.shape
        lbp_map = np.zeros((h-2, w-2), np.uint8)
        neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
        for i in range(1, h-1):
            for j in range(1, w-1):
                center = img_gray[i, j]
                pat = 0
                for bit, (dx, dy) in enumerate(neighbors):
                    if img_gray[i+dx, j+dy] >= center:
                        pat |= (1 << (7 - bit))
                lbp_map[i-1, j-1] = pat
        lbp_vis = cv2.resize(lbp_map, (w, h), interpolation=cv2.INTER_NEAREST)
        lbp_vis = (lbp_vis.astype(float) / (lbp_vis.max()+1e-7) * 255).astype(np.uint8)

        # Danh sách các bước tiền xử lý, bao gồm ảnh resize
        imgs = [
            ("Ảnh resize (128x128)", cv2.cvtColor(cv2.resize(img_bgr, (128, 128)), cv2.COLOR_BGR2RGB)),
            ("Ảnh xám", img_gray),
            ("Cân bằng histogram", img_enhanced),
            ("LBP Map", lbp_vis),
            ("GrabCut Mask", FeatureExtractor._quick_grabcut(img_bgr))
        ]

        # Xếp các ảnh thành hàng ngang với kích thước lớn hơn
        for idx, (title, im) in enumerate(imgs):
            frame = tk.LabelFrame(image_row, text=title, bg='white', font=('Arial', 10, 'bold'))
            frame.pack(side=tk.LEFT, padx=10, pady=10, fill=tk.BOTH, expand=True)
            im_pil = Image.fromarray(im) if len(im.shape) == 2 else Image.fromarray(im)
            im_pil.thumbnail((400, 300), Image.Resampling.LANCZOS)  # Tăng kích thước lên (400, 300)
            ph = ImageTk.PhotoImage(im_pil)
            lbl = tk.Label(frame, image=ph, bg='white')
            lbl.image = ph
            lbl.pack(pady=5)

        # TAB 3: Biểu đồ màu
        t3 = tk.Frame(nb, bg='white'); nb.add(t3, text="Biểu đồ màu")
        
        # Tính toán lại các đặc trưng nếu chưa có
        if color is None:
            color_feat = FeatureExtractor.color(img_bgr)
        else:
            color_feat = color
            
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))
        h_, s_, v_ = color_feat[:8], color_feat[8:16], color_feat[16:]
        x = np.arange(8)
        ax1.bar(x, h_, color='#e74c3c', alpha=0.8, edgecolor='black', linewidth=0.6)
        ax1.set_title("Histogram Hue")
        ax1.set_xlabel("Bin")
        ax1.set_ylabel("Tần suất")
        ax1.set_xticks(x)
        ax1.grid(True, alpha=0.3)
        
        ax2.bar(x, s_, color='#2ecc71', alpha=0.8, edgecolor='black', linewidth=0.6)
        ax2.set_title("Histogram Saturation")
        ax2.set_xlabel("Bin")
        ax2.set_ylabel("Tần suất")
        ax2.set_xticks(x)
        ax2.grid(True, alpha=0.3)
        
        ax3.bar(x, v_, color='#3498db', alpha=0.8, edgecolor='black', linewidth=0.6)
        ax3.set_title("Histogram Value")
        ax3.set_xlabel("Bin")
        ax3.set_ylabel("Tần suất")
        ax3.set_xticks(x)
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        FigureCanvasTkAgg(fig, t3).get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # TAB 4: LBP Histogram
        t4 = tk.Frame(nb, bg='white'); nb.add(t4, text="LBP Histogram")
        
        # Tính toán lại LBP nếu chưa có
        if lbp is None:
            lbp_feat = FeatureExtractor.lbp(img_gray)
        else:
            lbp_feat = lbp
            
        fig3, ax3 = plt.subplots(figsize=(10, 5))
        ax3.bar(range(len(lbp_feat)), lbp_feat, color='skyblue', edgecolor='navy', alpha=0.8)
        ax3.set_title("Local Binary Pattern (LBP) - 64 bins")
        ax3.set_xlabel("Bin")
        ax3.set_ylabel("Tần suất")
        ax3.grid(True, alpha=0.3)
        plt.tight_layout()
        FigureCanvasTkAgg(fig3, t4).get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # TAB 5: Đặc trưng & Cosine
        t5 = tk.Frame(nb, bg='white'); nb.add(t5, text="Đặc trưng & Cosine")
        
        main_frame = tk.Frame(t5, bg='white')
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        canvas = tk.Canvas(main_frame, bg='white')
        scrollbar = ttk.Scrollbar(main_frame, orient=tk.VERTICAL, command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg='white')
        
        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        cosine_info = tk.LabelFrame(scrollable_frame, text="THÔNG TIN COSINE SIMILARITY", 
                                  bg='white', font=('Arial',12,'bold'))
        cosine_info.pack(fill=tk.X, padx=10, pady=10)
        
        info_text = f"""
ĐỘ ĐO COSINE SIMILARITY:
• Cosine Similarity: {s:.6f} ({percentage:.2f}%)
• Trọng số LBP: {self.sys.w_lbp}
• Trọng số Color: {self.sys.w_col}

CÔNG THỨC:
similarity = cos(θ) = (A·B) / (||A|| × ||B||)
Trong đó:
- A: Vector đặc trưng truy vấn
- B: Vector đặc trưng ảnh trong database
- ||A||, ||B||: Độ dài (norm) của vector
"""
        info_label = tk.Text(cosine_info, wrap=tk.WORD, font=('Arial', 11),
                           bg='#f8f9fa', relief=tk.FLAT, height=8)
        info_label.insert(tk.END, info_text.strip())
        info_label.config(state=tk.DISABLED)
        info_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # TAB 6: Mô tả & Phân tích
        t6 = tk.Frame(nb, bg='white'); nb.add(t6, text="Mô tả & Phân tích")
        
        main_frame6 = tk.Frame(t6, bg='white')
        main_frame6.pack(fill=tk.BOTH, expand=True)
        
        canvas6 = tk.Canvas(main_frame6, bg='white')
        scrollbar6 = ttk.Scrollbar(main_frame6, orient=tk.VERTICAL, command=canvas6.yview)
        scrollable_frame6 = tk.Frame(canvas6, bg='white')
        
        scrollable_frame6.bind("<Configure>", lambda e: canvas6.configure(scrollregion=canvas6.bbox("all")))
        canvas6.create_window((0, 0), window=scrollable_frame6, anchor="nw")
        canvas6.configure(yscrollcommand=scrollbar6.set)
        
        canvas6.pack(side="left", fill="both", expand=True)
        scrollbar6.pack(side="right", fill="y")

        color_analysis = tk.LabelFrame(scrollable_frame6, text="PHÂN TÍCH MÀU SẮC", 
                                 bg='white', font=('Arial',12,'bold'))
        color_analysis.pack(fill=tk.X, padx=10, pady=10)
        
        ratios = FeatureExtractor._color_ratios(img_bgr)
        d = {'lbp': lbp_feat, 'color': color_feat, 'stats': {'ratios': ratios}}
        desc = self.sys.gen_desc(p, d)
        
        color_text = f"""
MÔ TẢ TỰ ĐỘNG: {desc}

PHÂN BỐ MÀU SẮC:
• Trắng: {ratios['white']:.3f} ({ratios['white']*100:.1f}%)
• Đen: {ratios['black']:.3f} ({ratios['black']*100:.1f}%)
• Xám: {ratios['gray']:.3f} ({ratios['gray']*100:.1f}%)
• Cam/Vàng: {ratios['ginger']:.3f} ({ratios['ginger']*100:.1f}%)
• Đỏ/Hồng: {ratios['red']:.3f} ({ratios['red']*100:.1f}%)
• Xanh lá: {ratios['green']:.3f} ({ratios['green']*100:.1f}%)
• Xanh dương: {ratios['blue']:.3f} ({ratios['blue']*100:.1f}%)
• Tím: {ratios['purple']:.3f} ({ratios['purple']*100:.1f}%)
• Xanh ngọc: {ratios['cyan']:.3f} ({ratios['cyan']*100:.1f}%)

THÔNG TIN KẾT CẤU:
• Độ lệch chuẩn LBP: {np.std(lbp_feat):.6f}
• Phân loại kết cấu: {'Mịn' if np.std(lbp_feat) <= 0.015 else 'Có hoa văn' if np.std(lbp_feat) <= 0.03 else 'Phức tạp'}
"""
        color_label = tk.Text(color_analysis, wrap=tk.WORD, font=('Arial', 11),
                        bg='#f8f9fa', relief=tk.FLAT, height=12)
        color_label.insert(tk.END, color_text.strip())
        color_label.config(state=tk.DISABLED)
        color_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        fig6, ax6 = plt.subplots(figsize=(10, 6))
        colors = ['white', 'black', 'gray', 'ginger', 'red', 'green', 'blue', 'purple', 'cyan']
        values = [ratios[c] for c in colors]
        percentages = [v * 100 for v in values]  # Chuyển đổi sang phần trăm
        color_names = ['Trắng', 'Đen', 'Xám', 'Cam', 'Đỏ', 'Xanh lá', 'Xanh dương', 'Tím', 'Xanh ngọc']
        color_hex = ['#FFFFFF', '#000000', '#808080', '#FFA500', '#FF0000', '#00FF00', '#0000FF', '#800080', '#00FFFF']
        
        bars = ax6.bar(color_names, values, color=color_hex, edgecolor='black', alpha=0.8)
        ax6.set_title('PHÂN BỐ TỶ LỆ MÀU SẮC TRONG ẢNH')
        ax6.set_ylabel('Tỷ lệ')
        ax6.set_xticklabels(color_names, rotation=45)
        ax6.grid(True, alpha=0.3)
        
        for bar, value, percent in zip(bars, values, percentages):
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.3f}\n({percent:.1f}%)', ha='center', va='bottom', fontweight='bold', fontsize=8)
        
        plt.tight_layout()
        FigureCanvasTkAgg(fig6, scrollable_frame6).get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # TAB 7: Thông tin file
        t7 = tk.Frame(nb, bg='white'); nb.add(t7, text="Thông tin file")
        
        file_info = f"""
THÔNG TIN FILE:
• Tên file: {os.path.basename(p)}
• Đường dẫn: {p}
• Kích thước ảnh: {img_bgr.shape[1]} x {img_bgr.shape[0]} pixels
• Số kênh màu: {img_bgr.shape[2]}
• Định dạng: {os.path.splitext(p)[1].upper()}

THÔNG TIN ĐẶC TRƯNG:
• Kích thước vector LBP: 64 chiều
• Kích thước vector Color: 24 chiều
• Độ tương đồng Cosine: {s:.6f} ({percentage:.2f}%)
• Xếp hạng: Top {rank}
"""
        info_box = tk.Text(t7, wrap=tk.WORD, font=('Arial', 11),
                     bg='#f8f9fa', relief=tk.FLAT)
        info_box.insert(tk.END, file_info.strip())
        info_box.config(state=tk.DISABLED)
        info_box.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def view_dataset(self, mode):
        data = self.sys.vec
        if not data:
            messagebox.showinfo("Thông báo", "Không có dữ liệu!"); return
        
        win = tk.Toplevel(self.root)
        win.title(f"Tập dữ liệu - {len(data)} ảnh")
        win.geometry("900x600")
        
        canvas = tk.Canvas(win, bg='white')
        scrollbar = ttk.Scrollbar(win, orient=tk.VERTICAL, command=canvas.yview)
        frame = tk.Frame(canvas, bg='white')
        
        canvas.create_window(0, 0, window=frame, anchor=tk.NW)
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        for i, (p, d) in enumerate(list(data.items())[:200]):
            row, col = i // 5, i % 5
            try:
                img = Image.open(p)
                img.thumbnail((120, 100), Image.Resampling.LANCZOS)
                ph = ImageTk.PhotoImage(img)
                
                img_frame = tk.Frame(frame, bg='white', relief=tk.RAISED, bd=1)
                img_frame.grid(row=row, column=col, padx=5, pady=5, sticky='nsew')
                
                lbl = tk.Label(img_frame, image=ph, bg='white', cursor='hand2')
                lbl.image = ph
                lbl.pack(pady=2)
                
                file_label = tk.Label(img_frame, text=os.path.basename(p), 
                                    font=('Arial', 7), bg='white', wraplength=100)
                file_label.pack(pady=2)
                
                desc_label = tk.Label(img_frame, text=self.sys.desc.get(p, 'N/A'), 
                                    font=('Arial', 6), bg='white', fg='#666666')
                desc_label.pack(pady=1)
                
                lbl.bind("<Button-1>", lambda e, path=p: 
                        self.open_detail(path, 1.0, None, None, 1, None, None))
                        
            except Exception as e:
                continue
        
        frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        
        for i in range(5):
            frame.columnconfigure(i, weight=1)

# ==============================================================================
# 5. CHẠY HỆ THỐNG
# ==============================================================================
def run():
    dataset_path = "C:/Users/TranPhuong/Documents/DPT/extracted_images/extracted_images"
    need_process = not os.path.exists('data_features.pkl')
    
    if need_process:
        print("Bắt đầu tiền xử lý...")
        pp = DataPreprocessor()
        count = pp.run(dataset_path)
        if count == 0:
            print("Lỗi xử lý dữ liệu!")
            return
        print("Trích xuất đặc trưng...")
        FeatureExtractor().build("processed_images")
    else:
        print("Đã có dữ liệu đặc trưng.")
    
    try:
        sys = CatImageSearchSystem(w_lbp=0.6, w_col=0.4)
    except Exception as e:
        print(f"Lỗi khi khởi tạo hệ thống: {e}")
        print("Thử xóa và tạo lại dữ liệu...")
        if os.path.exists('data_features.pkl'):
            os.remove('data_features.pkl')
        pp = DataPreprocessor()
        count = pp.run(dataset_path)
        FeatureExtractor().build("processed_images")
        sys = CatImageSearchSystem(w_lbp=0.6, w_col=0.4)
    
    root = tk.Tk()
    CatSearchGUI(root, sys)
    root.mainloop()

if __name__ == "__main__":
    run()