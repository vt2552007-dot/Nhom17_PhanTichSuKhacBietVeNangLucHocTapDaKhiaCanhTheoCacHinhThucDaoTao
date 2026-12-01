# DE TAI 10
# Phan tich su khac biet ve nang luc hoc tap da khia canh theo cac hinh thuc dao tao
# Chay file nay trong thu muc cung voi Nhom17_PhanTichSuKhacBietVeNangLucHocTapDaKhiaCanhTheoCacHinhThucDaoTao.csv

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations
from scipy import stats
from scipy.stats import chi2
from statsmodels.multivariate.manova import MANOVA
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway
BIEN_PHU_THUOC = ['theory_score', 'lab_score', 'project_score', 'lms_interaction', 'ontime_rate']
NHAN_BIEN = ['Điểm thi lý thuyết (X1)', 'Điểm bài tập lab (X2)', 'Điểm đồ án nhóm (X3)', 'Tương tác LMS (X4)', 'Tỷ lệ đúng hạn % (X5)']
BIEN_DOC_LAP = 'mode'
THU_TU_NHOM = ['Offline', 'Online', 'Blended']
MIEN = {'theory_score': (0, 10), 'lab_score': (0, 10), 'project_score': (0, 10), 'lms_interaction': (0, 1000), 'ontime_rate': (0, 100)}
ALPHA = 0.05
nhat_ky = []

# ==================================================
# KHOI TAO CHUONG TRINH VA DOC DU LIEU
# ==================================================

def ghi(x):
    print(x)
    nhat_ky.append(str(x))

def doc_du_lieu(path):
    ghi(' DOC FILE DU LIEU ')
    try:
        df = pd.read_csv(path)
        ghi(f'-> Doc file thanh cong: {len(df)} dong, {len(df.columns)} cot')
        return df
    except FileNotFoundError:
        ghi(f"[LOI] Khong tim thay file tai duong dan '{path}'.")
        return None

# ==================================================
# TIEN XU LY DU LIEU
# ==================================================

def clean_data(df):
    df = df.copy()
    ghi(f'Số dòng ban đầu: {len(df)}')
    df.columns = df.columns.str.strip()
    df = df.rename(columns={'Mã SV': 'student_id', 'Hình thức đào tạo': 'mode', 'Điểm thi lý thuyết': 'theory_score', 'Điểm bài tập lab': 'lab_score', 'Điểm đồ án nhóm': 'project_score', 'Tương tác LMS': 'lms_interaction', 'Tỷ lệ đúng hạn (%)': 'ontime_rate'})
    df = df[['student_id', 'mode'] + BIEN_PHU_THUOC]
    thieu_truoc = df[BIEN_PHU_THUOC].isna().sum().sum()
    for c in BIEN_PHU_THUOC:
        df[c] = df[c].astype(str).str.replace('%', '', regex=False).str.replace(',', '.', regex=False)
        df[c] = pd.to_numeric(df[c], errors='coerce')
    ghi(f'Số giá trị sai định dạng chuyển thành NaN: {df[BIEN_PHU_THUOC].isna().sum().sum() - thieu_truoc}')
    nhan = df['mode'].astype(str).str.strip().str.lower()
    df['mode'] = np.select([nhan.isin(['offline', 'truyền thống']), nhan.isin(['online', 'trực tuyến']), nhan.isin(['blended', 'kết hợp'])], ['Offline', 'Online', 'Blended'], default=None)
    df['student_id'] = df['student_id'].astype('string').str.strip().str.upper()
    df['student_id'] = df['student_id'].replace('', pd.NA)
    n = len(df)
    df = df.dropna(subset=['student_id'])
    ghi(f'Số dòng thiếu mã sinh viên bị loại: {n - len(df)}')
    n = len(df)
    df = df.drop_duplicates().drop_duplicates(subset='student_id')
    ghi(f'Số dòng trùng lặp đã loại: {n - len(df)}')
    ngoai_mien = 0
    for c, (thap, cao) in MIEN.items():
        sai = (df[c] < thap) | (df[c] > cao)
        ngoai_mien += sai.sum()
        df.loc[sai, c] = np.nan
    ghi(f'Số giá trị ngoài miền hợp lệ (chuyển thành NaN): {ngoai_mien}')
    n = len(df)
    df = df.dropna(subset=['mode'])
    ghi(f'Số dòng thiếu nhãn nhóm bị loại: {n - len(df)}')
    n = len(df)
    df = df[df[BIEN_PHU_THUOC].isna().sum(axis=1) <= 2]
    ghi(f'Số dòng thiếu quá 2/5 biến bị loại: {n - len(df)}')
    ghi(f'Số ô thiếu được điền bằng median theo nhóm: {df[BIEN_PHU_THUOC].isna().sum().sum()}')
    for c in BIEN_PHU_THUOC:
        df[c] = df[c].fillna(df.groupby('mode')[c].transform('median'))
        df[c] = df[c].fillna(df[c].median())
    df = df.reset_index(drop=True)
    ghi(f'Số giá trị thiếu còn lại: {df[BIEN_PHU_THUOC].isna().sum().sum()}')
    ghi(f'Số dòng cuối cùng: {len(df)}')
    df.to_csv('du_lieu_sach.csv', index=False, encoding='utf-8-sig')
    return df

# ==================================================
# THONG KE MO TA VA VE BIEU DO
# ==================================================

def thong_ke_mo_ta(df):
    ghi('\n THONG KE MO TA THEO NHOM ')
    nhom = df.groupby(BIEN_DOC_LAP)[BIEN_PHU_THUOC]
    bang = nhom.agg(['count', 'mean', 'std']).round(2).reindex(THU_TU_NHOM)
    ghi('-> So quan trac, trung binh, do lech chuan:\n' + str(bang.T))
    ghi('\n-> describe() theo nhom:\n' + str(nhom.describe().round(2).T))
    return bang

def ve_bieu_do(df):
    ghi('\n VE BIEU DO ')
    sns.set_theme(style='whitegrid')
    for loai, ten in [('cot', 'Trung bình ± độ lệch chuẩn'), ('hop', 'Phân phối (biểu đồ hộp)')]:
        fig, truc = plt.subplots(2, 3, figsize=(11, 7.2))
        truc = truc.ravel()
        for ax, bien, nhan in zip(truc, BIEN_PHU_THUOC, NHAN_BIEN):
            if loai == 'cot':
                sns.barplot(data=df, x=BIEN_DOC_LAP, y=bien, order=THU_TU_NHOM, errorbar='sd', capsize=0.15, hue=BIEN_DOC_LAP, palette='Set2', legend=False, ax=ax)
            else:
                sns.boxplot(data=df, x=BIEN_DOC_LAP, y=bien, order=THU_TU_NHOM, hue=BIEN_DOC_LAP, palette='Set2', legend=False, ax=ax)
            ax.set_title(nhan, fontsize=11)
            ax.set_xlabel('')
            ax.set_ylabel('')
        truc[-1].axis('off')
        fig.suptitle(f'{ten} theo hình thức đào tạo', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'bieu_do_{loai}.png', dpi=200)
        ghi(f'-> Da luu bieu_do_{loai}.png')
        plt.close(fig)

# ==================================================
# PHAN TICH MANOVA
# ==================================================

def kiem_dinh_manova(df):
    ghi('\n===== KIEM DINH MANOVA =====')
    group = BIEN_DOC_LAP
    ys = BIEN_PHU_THUOC
    df = df[[group] + ys].copy()
    counts = df.groupby(group).size().reindex(THU_TU_NHOM)
    N, g, p = (len(df), 3, 5)
    ghi(f'Cỡ mẫu mỗi nhóm: {counts.to_dict()}')
    ghi(f'Điều kiện ni > p: {bool((counts > p).all())}')
    ghi(f'Điều kiện N-g > p: {N - g > p}')
    Y = df[ys].to_numpy(dtype=float)
    grand = Y.mean(axis=0)
    E = np.zeros((p, p))
    H = np.zeros((p, p))
    for name, part in df.groupby(group):
        a = part[ys].to_numpy(dtype=float)
        center = a.mean(axis=0)
        E += (a - center).T @ (a - center)
        d = center - grand
        H += len(a) * np.outer(d, d)
    T = (Y - grand).T @ (Y - grand)
    ghi(f'T = E + H: {np.allclose(T, E + H)}')
    ghi(f'rank(E): {np.linalg.matrix_rank(E)} det(E): {np.linalg.det(E)}')
    ghi('Tương quan 5 biến:\n' + str(df[ys].corr()))
    if not ((counts > p).all() and N - g > p and (np.linalg.matrix_rank(E) == p)):
        raise ValueError('Chưa đạt điều kiện để chạy MANOVA chuẩn')
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, (name, part) in zip(axes, df.groupby(group)):
        a = part[ys].to_numpy(dtype=float)
        mean = a.mean(axis=0)
        S = np.cov(a, rowvar=False)
        delta = a - mean
        d2 = np.sort(np.einsum('ij,jk,ik->i', delta, np.linalg.inv(S), delta))
        theo = chi2.ppf((np.arange(1, len(a) + 1) - 0.5) / len(a), df=p)
        ax.scatter(theo, d2, s=12)
        ax.plot([0, max(theo.max(), d2.max())], [0, max(theo.max(), d2.max())], '--')
        ax.set_title(str(name))
        ax.set_xlabel('Chi-square lý thuyết')
        ax.set_ylabel('Mahalanobis d²')
    plt.tight_layout()
    plt.savefig('qq_mahalanobis.png', dpi=160)
    plt.close(fig)
    formula = ' + '.join(ys) + ' ~ C(' + group + ')'
    result = MANOVA.from_formula(formula, data=df).mv_test()
    ghi(result)
    key = 'C(' + group + ')'
    stat = result.results[key]['stat']
    wilks = stat.loc["Wilks' lambda"]
    w = wilks['Value']
    f = wilks['F Value']
    df1 = wilks['Num DF']
    df2 = wilks['Den DF']
    pv = wilks['Pr > F']
    ghi(f'Wilks Lambda: {w}')
    ghi(f'F: {f}')
    ghi(f'df1: {df1} df2: {df2}')
    ghi(f'p-value: {pv}')
    ghi('Kết luận: ' + ('Bác bỏ H0' if pv < 0.05 else 'Chưa đủ bằng chứng bác bỏ H0'))
    return pv

# ==================================================
# ANOVA VA PHAN TICH HAU KIEM
# ==================================================

def hau_kiem(df, MANOVA_P):
    ghi('\n===== HAU KIEM =====')
    nhom = THU_TU_NHOM
    bien = BIEN_PHU_THUOC
    if MANOVA_P >= ALPHA:
        ghi('MANOVA chua co y nghia o muc 0.05.')
        return
    ket_qua_anova = []
    for cot in bien:
        groups = [df.loc[df['mode'] == g, cot].dropna().to_numpy() for g in nhom]
        if any((len(x) < 2 for x in groups)):
            ghi(f'Bo qua {cot}: co nhom duoi 2 quan sat.')
            continue
        levene_p = stats.levene(*groups, center='median').pvalue
        if levene_p >= ALPHA:
            test = stats.f_oneway(*groups)
            loai = 'ANOVA'
        else:
            test = anova_oneway(groups, use_var='unequal')
            loai = 'Welch ANOVA'
        ket_qua_anova.append({'Bien': cot, 'Loai_kiem_dinh': loai, 'Levene_p': levene_p, 'F': test.statistic, 'p_value': test.pvalue})
    bang_anova = pd.DataFrame(ket_qua_anova)
    if bang_anova.empty:
        raise ValueError('Khong co bien nao du dieu kien de kiem dinh.')
    bang_anova['p_Holm'] = multipletests(bang_anova['p_value'].to_numpy(), method='holm')[1]
    bang_anova['Ket_luan'] = np.where(bang_anova['p_Holm'] < ALPHA, 'Co bang chung khac biet', 'Chua du bang chung khac biet')
    bang_anova.to_csv('ket_qua_anova.csv', index=False, encoding='utf-8-sig')
    ghi(bang_anova)
    bien_hau_kiem = bang_anova.loc[bang_anova['p_Holm'] < ALPHA, 'Bien'].tolist()
    ket_qua_cap = []
    for cot in bien_hau_kiem:
        for g1, g2 in combinations(nhom, 2):
            x = df.loc[df['mode'] == g1, cot].dropna()
            y = df.loc[df['mode'] == g2, cot].dropna()
            if len(x) < 2 or len(y) < 2:
                continue
            test = stats.ttest_ind(x, y, equal_var=False, nan_policy='omit')
            ket_qua_cap.append({'Bien': cot, 'Nhom_1': g1, 'Nhom_2': g2, 'N_1': len(x), 'N_2': len(y), 'Trung_binh_1': x.mean(), 'Trung_binh_2': y.mean(), 'T': test.statistic, 'p_value': test.pvalue})
    bang_cap = pd.DataFrame(ket_qua_cap)
    if not bang_cap.empty:
        bang_cap['p_Holm'] = multipletests(bang_cap['p_value'].to_numpy(), method='holm')[1]
        bang_cap['Ket_luan'] = np.where(bang_cap['p_Holm'] < ALPHA, 'Khac biet co y nghia', 'Chua co y nghia')
        bang_cap.to_csv('ket_qua_hau_kiem.csv', index=False, encoding='utf-8-sig')
        ghi(bang_cap)
    else:
        ghi('Khong co cap so sanh hop le de hau kiem.')
df_raw = doc_du_lieu('Nhom17_PhanTichSuKhacBietVeNangLucHocTapDaKhiaCanhTheoCacHinhThucDaoTao.csv')
df_clean = clean_data(df_raw)
thong_ke_mo_ta(df_clean)
ve_bieu_do(df_clean)
pv = kiem_dinh_manova(df_clean)
hau_kiem(df_clean, pv)
with open('nhat_ky_tong_hop.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(nhat_ky))
print('FINISHED', pv)
