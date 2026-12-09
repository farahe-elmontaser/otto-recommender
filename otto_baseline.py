# %% [markdown]
# # OTTO – Multi-Objective Recommender System
# ## Baseline : matrices de co-visitation + re-ranking
#
# **Idée :** deux articles qui apparaissent souvent ensemble dans les mêmes sessions
# (à peu de temps d'intervalle) sont "liés". Pour une session de test, on recommande :
# 1. les articles déjà vus dans la session (les plus récents et les plus "forts" d'abord),
# 2. puis les articles les plus liés à ceux-ci (co-visitation),
# 3. puis les articles les plus populaires pour compléter jusqu'à 20.
#
# Score attendu : environ 0.55 – 0.57 (le meilleur du leaderboard est ≈ 0.60).

# %%
import gc, os, time
from collections import Counter
import numpy as np
import pandas as pd

DATA_DIR = '/kaggle/input/otto-recommender-system'   # chemin des données sur Kaggle
N_TRAIN_SESSIONS = 2_000_000   # nb de sessions de train utilisées (max ≈ 12.9M). Plus = meilleur score mais plus lent
CHUNK_SESSIONS   = 20_000      # taille des blocs pour le calcul des paires (baisser si manque de RAM)
TOPK             = 20          # nb d'articles liés gardés par article
TYPE_MAP    = {'clicks': 0, 'carts': 1, 'orders': 2}
TYPE_WEIGHT = {0: 1, 1: 6, 2: 3}   # importance de chaque type d'événement

# %% [markdown]
# ## 1. Chargement des données (format jsonl → DataFrame)

# %%
import glob, json
found = glob.glob('/kaggle/input/**/test.jsonl', recursive=True)
if found:
    DATA_DIR = os.path.dirname(found[0])
print('Données trouvées dans :', DATA_DIR)

def load_jsonl(path, max_sessions=None, block=100_000):
    """Lit le fichier jsonl ligne par ligne et renvoie un DataFrame (session, aid, ts, type)."""
    assert os.path.exists(path), f'Fichier introuvable : {path}'
    parts = []
    sess, aids, tss, types = [], [], [], []
    def flush():
        parts.append(pd.DataFrame({
            'session': np.array(sess, dtype='int32'),
            'aid':     np.array(aids, dtype='int32'),
            'ts':      np.array(tss,  dtype='int32'),
            'type':    np.array(types, dtype='int8'),
        }))
        sess.clear(); aids.clear(); tss.clear(); types.clear()
    with open(path) as f:
        for i, line in enumerate(f):
            if max_sessions and i >= max_sessions:
                break
            d = json.loads(line)
            s = d['session']
            for e in d['events']:
                sess.append(s); aids.append(e['aid'])
                tss.append(e['ts'] // 1000)          # millisecondes -> secondes
                types.append(TYPE_MAP[e['type']])
            if (i + 1) % block == 0:
                flush()
    flush()
    return pd.concat(parts, ignore_index=True)

t0 = time.time()
test  = load_jsonl(f'{DATA_DIR}/test.jsonl')
train = load_jsonl(f'{DATA_DIR}/train.jsonl', max_sessions=N_TRAIN_SESSIONS)
print('test :', test.shape,  test.session.nunique(),  'sessions')
print('train:', train.shape, train.session.nunique(), 'sessions')
print(f'chargement : {time.time()-t0:.0f}s')

# %% [markdown]
# ## 2. Matrices de co-visitation
# On compte les paires (aid_x, aid_y) qui apparaissent dans la même session.
# - **clicks** : paires à moins de 24h, poids plus fort pour les événements récents
# - **carts_orders** : paires à moins de 24h, poids selon le type de aid_y (panier/commande comptent plus)
# - **buy2buy** : paires entre paniers/commandes à moins de 14 jours

# %%
data = pd.concat([train, test], ignore_index=True)
del train; gc.collect()
data = data.sort_values(['session', 'ts'], ascending=[True, False])
data['n'] = data.groupby('session').cumcount()
data = data[data['n'] < 30].drop(columns='n')       # on garde les 30 derniers événements par session
TS_MIN, TS_MAX = data['ts'].min(), data['ts'].max()
sessions = data['session'].unique()
SHIFT = np.int64(21)                                   # aid < 2^21 → on encode la paire dans un int64

def covisitation(kind):
    acc_keys, acc_w = [], []
    for i in range(0, len(sessions), CHUNK_SESSIONS):
        s_lo, s_hi = sessions[i], sessions[min(i + CHUNK_SESSIONS, len(sessions)) - 1]
        df = data[(data.session >= s_lo) & (data.session <= s_hi)]
        if kind == 'buy2buy':
            df = df[df['type'] > 0]
        df = df.merge(df, on='session')
        max_dt = 14 * 24 * 3600 if kind == 'buy2buy' else 24 * 3600
        df = df[((df.ts_x - df.ts_y).abs() < max_dt) & (df.aid_x != df.aid_y)]
        df = df.drop_duplicates(['session', 'aid_x', 'aid_y'])
        if kind == 'clicks':
            w = 1 + 3 * (df.ts_x.values - TS_MIN) / (TS_MAX - TS_MIN)
        elif kind == 'carts_orders':
            w = df.type_y.map(TYPE_WEIGHT).values.astype('float32')
        else:
            w = np.ones(len(df), dtype='float32')
        key = (df.aid_x.values.astype('int64') << SHIFT) | df.aid_y.values.astype('int64')
        g = pd.Series(w, index=key).groupby(level=0).sum()
        acc_keys.append(g.index.values); acc_w.append(g.values.astype('float32'))
        if len(acc_keys) >= 20:                        # on regroupe régulièrement pour économiser la RAM
            g = pd.Series(np.concatenate(acc_w), index=np.concatenate(acc_keys)).groupby(level=0).sum()
            acc_keys, acc_w = [g.index.values], [g.values.astype('float32')]
    g = pd.Series(np.concatenate(acc_w), index=np.concatenate(acc_keys)).groupby(level=0).sum()
    top = pd.DataFrame({'aid_x': (g.index.values >> SHIFT).astype('int32'),
                        'aid_y': (g.index.values & ((1 << SHIFT) - 1)).astype('int32'),
                        'w': g.values})
    top = top.sort_values(['aid_x', 'w'], ascending=[True, False])
    top = top[top.groupby('aid_x').cumcount() < TOPK]
    # dictionnaire : aid → liste de ses TOPK articles les plus liés
    ax = top.aid_x.values
    cut = np.flatnonzero(np.diff(ax)) + 1
    keys = ax[np.r_[0, cut]] if len(ax) else []
    return {int(k): v.tolist() for k, v in zip(keys, np.split(top.aid_y.values, cut))}

t0 = time.time()
top_clicks  = covisitation('clicks');       print('clicks ok',       len(top_clicks),  f'{time.time()-t0:.0f}s')
top_orders  = covisitation('carts_orders'); print('carts_orders ok', len(top_orders),  f'{time.time()-t0:.0f}s')
top_buy2buy = covisitation('buy2buy');      print('buy2buy ok',      len(top_buy2buy), f'{time.time()-t0:.0f}s')
del data; gc.collect()

# %% [markdown]
# ## 3. Re-ranking : 20 recommandations par session et par type

# %%
# articles les plus populaires dans le test (pour compléter les listes trop courtes)
top_clicks_pop = test.loc[test['type'] == 0, 'aid'].value_counts().index.values[:20].tolist()
top_orders_pop = test.loc[test['type'] == 2, 'aid'].value_counts().index.values[:20].tolist()

def fill(result, popular):
    result = list(dict.fromkeys(result))
    return (result + [a for a in popular if a not in result])[:20]

def suggest_clicks(aids, types):
    unique_aids = list(dict.fromkeys(aids[::-1]))          # du plus récent au plus ancien
    if len(unique_aids) >= 20:
        weights = np.logspace(0.1, 1, len(aids), base=2) - 1   # les événements récents pèsent plus
        c = Counter()
        for a, w, t in zip(aids, weights, types):
            c[a] += w * TYPE_WEIGHT[t]
        return [a for a, _ in c.most_common(20)]
    c = Counter()
    for a in unique_aids:
        c.update(top_clicks.get(a, []))
    candidates = [a for a, _ in c.most_common(40) if a not in unique_aids]
    return fill(unique_aids + candidates, top_clicks_pop)

def suggest_buys(aids, types):
    unique_aids = list(dict.fromkeys(aids[::-1]))
    unique_buys = list(dict.fromkeys([a for a, t in zip(aids[::-1], types[::-1]) if t > 0]))
    if len(unique_aids) >= 20:
        weights = np.logspace(0.5, 1, len(aids), base=2) - 1
        c = Counter()
        for a, w, t in zip(aids, weights, types):
            c[a] += w * TYPE_WEIGHT[t]
        for a in unique_buys:
            for b in top_buy2buy.get(a, []):
                c[b] += 0.1
        return [a for a, _ in c.most_common(20)]
    c = Counter()
    for a in unique_aids:
        c.update(top_orders.get(a, []))
    for a in unique_buys:
        c.update(top_buy2buy.get(a, []))
    candidates = [a for a, _ in c.most_common(40) if a not in unique_aids]
    return fill(unique_aids + candidates, top_orders_pop)

t0 = time.time()
test = test.sort_values(['session', 'ts'], kind='stable')
s_arr = test['session'].values
cut = np.flatnonzero(np.diff(s_arr)) + 1
all_aids  = np.split(test['aid'].values, cut)
all_types = np.split(test['type'].values, cut)
sess_ids, pred_clicks, pred_buys = [], [], []
for s, a_arr, t_arr in zip(s_arr[np.r_[0, cut]], all_aids, all_types):
    aids, types = a_arr.tolist(), t_arr.tolist()
    sess_ids.append(s)
    pred_clicks.append(' '.join(map(str, suggest_clicks(aids, types))))
    pred_buys.append(' '.join(map(str, suggest_buys(aids, types))))
print(f're-ranking : {time.time()-t0:.0f}s')

# %% [markdown]
# ## 4. Fichier de soumission
# Format attendu : `session_type` (ex. `12899779_clicks`) et `labels` (20 aid séparés par des espaces).
# Pour les paniers et les commandes, on utilise la même liste.

# %%
sess_ids = np.array(sess_ids).astype(str)
sub = pd.concat([
    pd.DataFrame({'session_type': np.char.add(sess_ids, '_clicks'), 'labels': pred_clicks}),
    pd.DataFrame({'session_type': np.char.add(sess_ids, '_carts'),  'labels': pred_buys}),
    pd.DataFrame({'session_type': np.char.add(sess_ids, '_orders'), 'labels': pred_buys}),
], ignore_index=True)
sub.to_csv('submission.csv', index=False)
print(sub.shape)
sub.head()
