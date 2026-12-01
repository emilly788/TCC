"""Funções compartilhadas pelos notebooks de modelagem (5. Modelagem Preditiva - ...).

Desenho das variáveis
- BASE: 12 perguntas do questionário presentes em 2019, 2021 e 2023 (modelo 1).
- Acréscimos cumulativos: TEMPO_LAZER (modelo 2) e MEDIA_ESCOLA (modelo 3).
- Experimentais: INSE (2021 e 2023) e EQUIPAMENTO (2021).
- AUX: colunas auxiliares do parquet. NUNCA entram em X.
"""
import os
import gc
import pickle
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE

PROC = r"C:\Users\emill\Downloads\TCC\processed"
SEED = 42
LIMIAR = 0.5
ALVO = 'PROFICIENCIA_DESCRICAO'
UF_NOME = {11: 'RO', 12: 'AC', 13: 'AM', 14: 'RR', 15: 'PA', 16: 'AP', 17: 'TO', 21: 'MA', 22: 'PI', 23: 'CE',
           24: 'RN', 25: 'PB', 26: 'PE', 27: 'AL', 28: 'SE', 29: 'BA', 31: 'MG', 32: 'ES', 33: 'RJ', 35: 'SP',
           41: 'PR', 42: 'SC', 43: 'RS', 50: 'MS', 51: 'MT', 52: 'GO', 53: 'DF'}   # códigos do IBGE
AUX = ['UF', 'ID_ESCOLA', 'PROFICIENCIA_SAEB', 'ID_ORIGEM']

BASE = ['LOCALIZACAO', 'COR_RACA', 'ESCOL_MAE', 'FREQUENCIA_CONVERSA', 'QTD_COMPUTADOR',
        'QTD_CARRO', 'GARAGEM', 'IDADE_INTROD_ESC', 'REPROVACAO', 'TEMPO_ESTUDO',
        'TEMPO_TRAB_DOMES', 'POS_EF']
ECON = ['QTD_COMPUTADOR', 'QTD_CARRO', 'GARAGEM']
SEM_ECON = [v for v in BASE if v not in ECON]

# Experimento 2.1: baseline -> base -> + lazer -> + média da escola (cumulativo)
CONFIGS = {
    '0_baseline (REPROVACAO)': ['REPROVACAO'],
    '1_base': BASE,
    '2_+lazer': BASE + ['TEMPO_LAZER'],
    '3_+media': BASE + ['TEMPO_LAZER', 'MEDIA_ESCOLA'],
}
# Experimento 2.3 (2021 e 2023): INSE no lugar das variáveis econômicas
EXP_INSE = {
    'com_econ (modelo 1)': BASE,
    'sem_econ': SEM_ECON,
    'econ_por_INSE': SEM_ECON + ['INSE'],
}


# ----------------------------------------------------------------------------
# Dados e divisão treino/teste (única, estratificada, semente fixa, por aluno)
# ----------------------------------------------------------------------------
def carregar(ano):
    df = pd.read_parquet(os.path.join(PROC, f"Features_{ano}.parquet"), engine="pyarrow")
    assert set(df[ALVO].astype(str).unique()) <= {'Insuficiente', 'Proficiente'}
    df['y'] = (df[ALVO].astype(str) == 'Proficiente').astype(int)
    return df


def dividir(df, ano):
    """80/20 estratificado por classe, por aluno. Grava e reutiliza o split em processed/."""
    arq = os.path.join(PROC, f"split_{ano}.parquet")
    if os.path.exists(arq):
        s = pd.read_parquet(arq)
        assert len(s) == len(df) and (s['ID_ORIGEM'].values == df['ID_ORIGEM'].values).all()
        teste = s['teste'].values
    else:
        _, idx_te = train_test_split(df.index, test_size=0.20, random_state=SEED, stratify=df['y'])
        teste = df.index.isin(idx_te)
        pd.DataFrame({'ID_ORIGEM': df['ID_ORIGEM'].values, 'teste': teste}).to_parquet(arq, index=False)
    return df.index[~teste], df.index[teste]


def matriz_X(df, colunas):
    """Dummies (drop_first) das colunas escolhidas. MEDIA_ESCOLA é tratada à parte (por fold)."""
    cols = [c for c in colunas if c != 'MEDIA_ESCOLA']
    assert not set(cols) & set(AUX + [ALVO, 'y']), "coluna auxiliar/alvo em X"
    return pd.get_dummies(df[cols], drop_first=True, dtype=float)


def restringir(df, idx_tr, idx_te, colunas):
    """Mantém só alunos sem ausentes nas colunas do experimento (mesma divisão, n menor)."""
    cols = [c for c in colunas if c != 'MEDIA_ESCOLA']
    ok = df[cols].notna().all(axis=1)
    return idx_tr[ok.loc[idx_tr].values], idx_te[ok.loc[idx_te].values]


# ----------------------------------------------------------------------------
# MEDIA_ESCOLA: leave-one-out no treino; média cheia do treino nos demais
# ----------------------------------------------------------------------------
def add_media(tr, outros):
    """tr/outros: DataFrames com ID_ESCOLA e PROFICIENCIA_SAEB. Escola sem outro aluno -> média global."""
    g = tr.groupby('ID_ESCOLA')['PROFICIENCIA_SAEB'].agg(['sum', 'count'])
    s = tr['ID_ESCOLA'].map(g['sum'])
    n = tr['ID_ESCOLA'].map(g['count'])
    gm = tr['PROFICIENCIA_SAEB'].mean()
    tr = tr.assign(MEDIA_ESCOLA=((s - tr['PROFICIENCIA_SAEB']) / (n - 1)).fillna(gm))
    m = g['sum'] / g['count']
    outros = [o.assign(MEDIA_ESCOLA=o['ID_ESCOLA'].map(m).fillna(gm)) for o in outros]
    return tr, outros


# ----------------------------------------------------------------------------
# Modelo (Regressão Logística com pesos de classe) e métricas
# ----------------------------------------------------------------------------
def ajustar(X, y, estrategia='pesos', algoritmo='logit'):
    """estrategia: 'pesos' (GLM com pesos de classe), 'undersampling' (RandomUnderSampler),
    'smote' (SMOTE, k=5) ou 'nenhum' (sem balanceamento). Os balanceadores atuam só em (X, y) de treino.
    algoritmo: 'logit' (regressão logística), 'arvore' (DecisionTreeClassifier) ou 'rf' (RandomForestClassifier),
    ambos com os hiperparâmetros fixos do trabalho (sem busca)."""
    if algoritmo in ('arvore', 'rf'):
        if estrategia == 'undersampling':
            X, y = RandomUnderSampler(random_state=SEED).fit_resample(X, y)
        elif estrategia == 'smote':
            X, y = SMOTE(random_state=SEED, k_neighbors=5).fit_resample(X, y)
        elif estrategia not in ('pesos', 'nenhum'):
            raise ValueError(estrategia)
        if algoritmo == 'rf':
            return RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=5,
                                          random_state=SEED, n_jobs=-1,
                                          class_weight='balanced_subsample' if estrategia == 'pesos' else None).fit(X, y)
        return DecisionTreeClassifier(max_depth=10, min_samples_split=20, min_samples_leaf=10,
                                      random_state=SEED,
                                      class_weight='balanced' if estrategia == 'pesos' else None).fit(X, y)
    if estrategia == 'pesos':
        n = len(y)
        w = y.map({0: n / (2 * (y == 0).sum()), 1: n / (2 * (y == 1).sum())})
        return sm.GLM(y, sm.add_constant(X, has_constant='add'),
                      family=sm.families.Binomial(), freq_weights=w).fit()
    if estrategia == 'undersampling':
        X, y = RandomUnderSampler(random_state=SEED).fit_resample(X, y)
    elif estrategia == 'smote':
        X, y = SMOTE(random_state=SEED, k_neighbors=5).fit_resample(X, y)
    elif estrategia != 'nenhum':
        raise ValueError(estrategia)
    return sm.Logit(y, sm.add_constant(X, has_constant='add')).fit(disp=False, maxiter=200)


def prever(modelo, X):
    if hasattr(modelo, 'predict_proba'):          # árvore (scikit-learn)
        return pd.Series(modelo.predict_proba(X)[:, 1], index=X.index)
    return modelo.predict(sm.add_constant(X, has_constant='add'))


def metricas(y, prob, limiar=LIMIAR):
    pred = (prob > limiar).astype(int)
    return {'acuracia': accuracy_score(y, pred),
            'precisao': precision_score(y, pred, zero_division=0),
            'recall': recall_score(y, pred, zero_division=0),
            'f1': f1_score(y, pred, zero_division=0),
            # classe Insuficiente (rótulo 0)
            'precisao_insuf': precision_score(y, pred, pos_label=0, zero_division=0),
            'recall_insuf': recall_score(y, pred, pos_label=0, zero_division=0),
            'auc': roc_auc_score(y, prob)}


def avaliar(df, idx_tr, idx_te, colunas, k=5, retornar_modelo=False, estrategia='pesos', algoritmo='logit'):
    """CV estratificada (k) no treino + avaliação final no teste.
    A MEDIA_ESCOLA, se pedida, é recalculada em cada fold só com o treino do fold."""
    usa_media = 'MEDIA_ESCOLA' in colunas
    Xall = matriz_X(df, colunas)
    aux = df[['ID_ESCOLA', 'PROFICIENCIA_SAEB']] if usa_media else None
    y = df['y']
    ytr = y.loc[idx_tr]

    def monta(i_fit, i_outros):
        Xf = Xall.loc[i_fit]
        Xo = [Xall.loc[i] for i in i_outros]
        if usa_media:
            trm, outros = add_media(aux.loc[i_fit], [aux.loc[i] for i in i_outros])
            Xf = Xf.assign(MEDIA_ESCOLA=trm['MEDIA_ESCOLA'])
            Xo = [x.assign(MEDIA_ESCOLA=o['MEDIA_ESCOLA']) for x, o in zip(Xo, outros)]
        return Xf, Xo

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED)
    folds = []
    for a, b in skf.split(idx_tr, ytr):
        i_a, i_b = idx_tr[a], idx_tr[b]
        Xa, (Xb,) = monta(i_a, [i_b])
        m = ajustar(Xa, y.loc[i_a], estrategia, algoritmo)
        folds.append(metricas(y.loc[i_b], prever(m, Xb)))
        del m, Xa, Xb          # o IRLS do statsmodels chega a ~6 GB de pico: libera entre os folds
        gc.collect()
    cv = pd.DataFrame(folds)

    Xtr, (Xte,) = monta(idx_tr, [idx_te])
    modelo = ajustar(Xtr, ytr, estrategia, algoritmo)
    prob = prever(modelo, Xte)
    teste = metricas(y.loc[idx_te], prob)

    res = {'estrategia': estrategia, 'algoritmo_modelo': algoritmo, 'n_treino': len(idx_tr), 'n_teste': len(idx_te), 'n_colunas_X': Xtr.shape[1]}
    for c in cv.columns:
        res[f'cv_{c}'] = cv[c].mean()
        res[f'cv_{c}_dp'] = cv[c].std()
        res[f'teste_{c}'] = teste[c]
    if retornar_modelo:
        return res, modelo, y.loc[idx_te], prob
    return res


# ----------------------------------------------------------------------------
# Cache de resultados (permite retomar execuções longas, como as com SMOTE)
# ----------------------------------------------------------------------------
def com_cache(nome, chave, fn):
    """Executa fn() só se a chave ainda não estiver no cache processed/cache_<nome>.pkl."""
    arq = os.path.join(PROC, f"cache_{nome}.pkl")
    cache = pickle.load(open(arq, 'rb')) if os.path.exists(arq) else {}
    if chave in cache:
        return cache[chave]
    val = fn()
    cache = pickle.load(open(arq, 'rb')) if os.path.exists(arq) else {}
    cache[chave] = val
    with open(arq, 'wb') as f:
        pickle.dump(cache, f)
    return val
