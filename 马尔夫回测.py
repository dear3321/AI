"""
马尔可夫链回测工具
─────────────────
从Binance API拉取历史K线数据，运行1-4阶马尔可夫回测。
支持选择：1/3/6个月 × 5分钟/15分钟

用法：python markov_backtest.py
"""

import urllib.request
import json
import time
import math
import os
import csv
from datetime import datetime, timedelta
from collections import defaultdict

# ═══════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════

SYMBOL = "BTCUSDT"
BASE_URL = "https://api.binance.com"

PERIOD_OPTIONS = {
    '1': ('1个月', 30),
    '2': ('3个月', 90),
    '3': ('6个月', 180),
}

INTERVAL_OPTIONS = {
    '1': ('5分钟', '5m', 5),
    '2': ('15分钟', '15m', 15),
}

# ═══════════════════════════════════════════════════════
# Binance API 数据拉取
# ═══════════════════════════════════════════════════════

def fetch_klines(symbol, interval, start_ms, end_ms, limit=1000):
    """从Binance拉取K线数据"""
    url = (f"{BASE_URL}/api/v3/klines?"
           f"symbol={symbol}&interval={interval}"
           f"&startTime={start_ms}&endTime={end_ms}&limit={limit}")
    
    req = urllib.request.Request(url)
    req.add_header('User-Agent', 'Mozilla/5.0')
    
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode())
        return data
    except Exception as e:
        print(f"  API错误: {e}")
        return []


def fetch_all_klines(symbol, interval, days, interval_minutes):
    """分批拉取全部K线数据"""
    end_dt = datetime.utcnow()
    start_dt = end_dt - timedelta(days=days)
    
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)
    
    total_expected = days * 24 * 60 // interval_minutes
    print(f"\n  目标: {symbol} {interval}, {days}天")
    print(f"  时间范围: {start_dt.strftime('%Y-%m-%d')} → {end_dt.strftime('%Y-%m-%d')}")
    print(f"  预估K线数: ~{total_expected}")
    
    all_klines = []
    cursor = start_ms
    batch = 0
    
    while cursor < end_ms:
        batch += 1
        data = fetch_klines(symbol, interval, cursor, end_ms, limit=1000)
        
        if not data:
            break
        
        all_klines.extend(data)
        
        # 移动游标到最后一根K线之后
        last_open_time = data[-1][0]
        cursor = last_open_time + interval_minutes * 60 * 1000
        
        pct = min(100, len(all_klines) / total_expected * 100)
        print(f"  批次{batch}: 已拉取 {len(all_klines)} 根 ({pct:.0f}%)", end='\r')
        
        if len(data) < 1000:
            break
        
        time.sleep(0.2)  # 避免频率限制
    
    print(f"  完成: 共拉取 {len(all_klines)} 根K线" + " " * 20)
    return all_klines


def parse_klines(raw_klines):
    """解析K线数据为结构化格式"""
    records = []
    for k in raw_klines:
        try:
            dt = datetime.utcfromtimestamp(k[0] / 1000)
            o = float(k[1])
            h = float(k[2])
            l = float(k[3])
            c = float(k[4])
            v = float(k[5])
            
            if o == 0:
                continue
            
            direction = 1 if c > o else (-1 if c < o else 0)
            change_pct = (c - o) / o * 100
            
            records.append({
                'dt': dt,
                'open': o,
                'high': h,
                'low': l,
                'close': c,
                'volume': v,
                'direction': direction,
                'change_pct': change_pct,
            })
        except:
            continue
    
    return records


# ═══════════════════════════════════════════════════════
# 马尔可夫分析核心
# ═══════════════════════════════════════════════════════

def build_transition_matrix(labels, order):
    """构建N阶转移矩阵"""
    trans = defaultdict(lambda: defaultdict(int))
    for i in range(len(labels) - order):
        state = tuple(labels[i:i+order])
        nxt = labels[i+order]
        trans[state][nxt] += 1
    return trans


def markov_backtest(labels, order, split_ratio=0.6):
    """
    马尔可夫回测：前split_ratio训练，后(1-split_ratio)测试
    返回: (全量准确率, 训练准确率, 测试准确率, 详细结果)
    """
    n = len(labels)
    
    # ─── 全量（留一法近似：用全量转移矩阵预测每一步）───
    trans_full = build_transition_matrix(labels, order)
    correct_full = 0
    total_full = 0
    
    for i in range(order, n):
        state = tuple(labels[i-order:i])
        counts = trans_full[state]
        tc = sum(counts.values())
        if tc == 0:
            continue
        pred = max(counts, key=counts.get)
        if labels[i] == pred:
            correct_full += 1
        total_full += 1
    
    # ─── 前向验证：用前60%训练，后40%测试 ───
    split = int(n * split_ratio)
    
    trans_train = build_transition_matrix(labels[:split], order)
    
    correct_test = 0
    total_test = 0
    correct_train = 0
    total_train = 0
    
    # 训练集准确率
    for i in range(order, split):
        state = tuple(labels[i-order:i])
        counts = trans_train[state]
        tc = sum(counts.values())
        if tc == 0:
            continue
        pred = max(counts, key=counts.get)
        if labels[i] == pred:
            correct_train += 1
        total_train += 1
    
    # 测试集准确率
    for i in range(split, n):
        state = tuple(labels[i-order:i])
        counts = trans_train[state]
        tc = sum(counts.values())
        if tc == 0:
            continue
        pred = max(counts, key=counts.get)
        if labels[i] == pred:
            correct_test += 1
        total_test += 1
    
    # ─── 逐状态详情 ───
    state_details = {}
    for state, counts in sorted(trans_full.items()):
        tc = sum(counts.values())
        if tc < 3:
            continue
        best = max(counts, key=counts.get)
        conf = counts[best] / tc * 100
        state_details[state] = {
            'predict': best,
            'confidence': conf,
            'total': tc,
            'counts': dict(counts),
        }
    
    return {
        'full_acc': correct_full / total_full * 100 if total_full else 0,
        'full_n': total_full,
        'train_acc': correct_train / total_train * 100 if total_train else 0,
        'train_n': total_train,
        'test_acc': correct_test / total_test * 100 if total_test else 0,
        'test_n': total_test,
        'states': state_details,
    }


def high_confidence_backtest(labels, order, threshold):
    """只在高置信度状态下出手"""
    trans = build_transition_matrix(labels, order)
    n = len(labels)
    
    correct = 0
    total = 0
    skipped = 0
    
    for i in range(order, n):
        state = tuple(labels[i-order:i])
        counts = trans[state]
        tc = sum(counts.values())
        if tc < 3:
            skipped += 1
            continue
        best = max(counts, key=counts.get)
        conf = counts[best] / tc * 100
        if conf < threshold:
            skipped += 1
            continue
        if labels[i] == best:
            correct += 1
        total += 1
    
    return {
        'acc': correct / total * 100 if total else 0,
        'total': total,
        'skipped': skipped,
        'hit_rate': total / (total + skipped) * 100 if (total + skipped) else 0,
    }


# ═══════════════════════════════════════════════════════
# 统计检验
# ═══════════════════════════════════════════════════════

def autocorrelation_test(signs, max_lag=5):
    """方向序列自相关检验"""
    n = len(signs)
    mean = sum(signs) / n
    var = sum((s - mean)**2 for s in signs) / n
    if var == 0:
        return {}
    
    results = {}
    se = 1.0 / math.sqrt(n)
    for lag in range(1, max_lag + 1):
        if lag >= n:
            break
        cov = sum((signs[i] - mean) * (signs[i+lag] - mean) 
                  for i in range(n - lag)) / (n - lag)
        ac = cov / var
        significant = abs(ac) > 1.96 * se
        results[lag] = {'ac': ac, 'se': se, 'significant': significant}
    
    return results


def runs_test(signs):
    """游程检验"""
    n_plus = sum(1 for s in signs if s > 0)
    n_minus = len(signs) - n_plus
    
    runs = 1
    for i in range(1, len(signs)):
        if signs[i] != signs[i-1]:
            runs += 1
    
    n_total = n_plus + n_minus
    if n_total < 2:
        return {'z': 0, 'p_random': 1.0}
    
    exp_runs = 1 + 2 * n_plus * n_minus / n_total
    var_runs = (2 * n_plus * n_minus * (2 * n_plus * n_minus - n_total)) / \
               (n_total**2 * (n_total - 1))
    
    if var_runs <= 0:
        return {'z': 0, 'p_random': 1.0}
    
    z = (runs - exp_runs) / math.sqrt(var_runs)
    return {'z': z, 'runs': runs, 'expected': exp_runs, 'random': abs(z) < 1.96}


def mutual_information(labels, order):
    """互信息计算"""
    n = len(labels)
    if n <= order:
        return 0, 0
    
    tgt = labels[order:]
    tc = defaultdict(int)
    for t in tgt:
        tc[t] += 1
    hy = -sum(c/len(tgt) * math.log2(c/len(tgt)) for c in tc.values() if c > 0)
    
    conds = [tuple(labels[i:i+order]) for i in range(n - order)]
    joint = defaultdict(lambda: defaultdict(int))
    xc = defaultdict(int)
    for x, y in zip(conds, tgt):
        joint[x][y] += 1
        xc[x] += 1
    
    hyx = 0
    for x in joint:
        px = xc[x] / len(tgt)
        for y in joint[x]:
            pyx = joint[x][y] / xc[x]
            if pyx > 0:
                hyx -= px * pyx * math.log2(pyx)
    
    mi = hy - hyx
    return mi, hy


# ═══════════════════════════════════════════════════════
# 滚动窗口分析
# ═══════════════════════════════════════════════════════

def rolling_accuracy(labels, order, window_size):
    """滚动窗口准确率，检验策略稳定性"""
    trans = build_transition_matrix(labels, order)
    n = len(labels)
    
    results_seq = []  # (index, correct_bool)
    for i in range(order, n):
        state = tuple(labels[i-order:i])
        counts = trans[state]
        tc = sum(counts.values())
        if tc == 0:
            continue
        pred = max(counts, key=counts.get)
        results_seq.append(1 if labels[i] == pred else 0)
    
    if len(results_seq) < window_size:
        return []
    
    rolling = []
    for i in range(len(results_seq) - window_size + 1):
        window = results_seq[i:i+window_size]
        acc = sum(window) / len(window) * 100
        rolling.append(acc)
    
    return rolling


# ═══════════════════════════════════════════════════════
# 报告生成
# ═══════════════════════════════════════════════════════

def print_report(records, interval_name, days):
    """生成完整回测报告"""
    
    # 过滤flat
    dirs = [r['direction'] for r in records if r['direction'] != 0]
    labels = ['UP' if d == 1 else 'DOWN' for d in dirs]
    signs = [1 if d == 1 else -1 for d in dirs]
    n = len(labels)
    
    up_count = sum(1 for l in labels if l == 'UP')
    down_count = n - up_count
    
    print(f"\n{'═'*70}")
    print(f"  马尔可夫回测报告")
    print(f"  {SYMBOL} · {interval_name} · 过去{days}天")
    print(f"  K线总数: {len(records)}, 有效(非flat): {n}")
    print(f"  UP: {up_count} ({up_count/n*100:.1f}%), DOWN: {down_count} ({down_count/n*100:.1f}%)")
    print(f"  时间范围: {records[0]['dt'].strftime('%Y-%m-%d %H:%M')} → "
          f"{records[-1]['dt'].strftime('%Y-%m-%d %H:%M')}")
    print(f"{'═'*70}")
    
    # ─── 1. 各阶马尔可夫准确率 ───
    print(f"\n{'─'*70}")
    print(f"  1. 马尔可夫准确率 (1-4阶)")
    print(f"{'─'*70}")
    print(f"  {'阶数':>4s}  {'全量':>8s}  {'训练60%':>10s}  {'测试40%':>10s}  {'过拟合差':>10s}")
    print(f"  {'─'*50}")
    
    best_order = 1
    best_test_acc = 0
    
    for order in range(1, 5):
        if n <= order + 5:
            continue
        result = markov_backtest(labels, order)
        overfit = result['train_acc'] - result['test_acc']
        
        print(f"  {order}阶    {result['full_acc']:>6.1f}%  "
              f"{result['train_acc']:>6.1f}%({result['train_n']:>4d})  "
              f"{result['test_acc']:>6.1f}%({result['test_n']:>4d})  "
              f"{overfit:>+6.1f}%")
        
        if result['test_acc'] > best_test_acc:
            best_test_acc = result['test_acc']
            best_order = order
    
    print(f"\n  → 最佳阶数(按测试集): {best_order}阶, 测试准确率: {best_test_acc:.1f}%")
    
    # ─── 2. 转移矩阵详情 ───
    for order in [2, 3]:
        if n <= order + 5:
            continue
        print(f"\n{'─'*70}")
        print(f"  2. {order}阶转移矩阵")
        print(f"{'─'*70}")
        
        result = markov_backtest(labels, order)
        
        for state, detail in sorted(result['states'].items()):
            state_str = ','.join(state)
            counts = detail['counts']
            up_n = counts.get('UP', 0)
            down_n = counts.get('DOWN', 0)
            total = detail['total']
            
            bar_len = 30
            up_bar = int(up_n / total * bar_len)
            down_bar = bar_len - up_bar
            bar = '█' * up_bar + '░' * down_bar
            
            marker = ' ★' if detail['confidence'] >= 60 else ''
            
            print(f"  {state_str:12s} → {detail['predict']:4s} "
                  f"{detail['confidence']:5.1f}% "
                  f"[{bar}] "
                  f"U:{up_n} D:{down_n}{marker}")
    
    # ─── 3. 高置信度过滤 ───
    print(f"\n{'─'*70}")
    print(f"  3. 高置信度出手过滤")
    print(f"{'─'*70}")
    
    for order in [2, 3]:
        if n <= order + 5:
            continue
        print(f"\n  {order}阶马尔可夫:")
        for thresh in [55, 60, 65, 70, 75]:
            hc = high_confidence_backtest(labels, order, thresh)
            if hc['total'] >= 5:
                net_correct = hc['total'] * hc['acc'] / 100
                net_edge = net_correct - hc['total'] * 0.5
                print(f"    ≥{thresh}%: 准确率 {hc['acc']:5.1f}%, "
                      f"出手 {hc['total']:>5d}/{hc['total']+hc['skipped']} "
                      f"({hc['hit_rate']:4.0f}%), "
                      f"净优势 {net_edge:>+.0f}笔")
    
    # ─── 4. 自相关检验 ───
    print(f"\n{'─'*70}")
    print(f"  4. 方向序列自相关")
    print(f"{'─'*70}")
    
    ac_results = autocorrelation_test(signs)
    for lag, r in ac_results.items():
        sig_mark = ' ** (p<0.05)' if r['significant'] else ''
        print(f"    lag-{lag}: {r['ac']:+.4f}{sig_mark}")
    
    # ─── 5. 游程检验 ───
    print(f"\n{'─'*70}")
    print(f"  5. 游程检验")
    print(f"{'─'*70}")
    
    rt = runs_test(signs)
    print(f"    Z统计量: {rt['z']:.4f}")
    print(f"    结论: {'序列接近随机' if rt.get('random', True) else '★ 存在非随机规律'}")
    
    # ─── 6. 互信息 ───
    print(f"\n{'─'*70}")
    print(f"  6. 互信息（可预测信息量）")
    print(f"{'─'*70}")
    
    for order in [1, 2, 3]:
        mi, hy = mutual_information(labels, order)
        if hy > 0:
            print(f"    {order}阶: MI={mi:.4f} bits ({mi/hy*100:.2f}% of entropy)")
    
    # ─── 7. 滚动窗口稳定性 ───
    print(f"\n{'─'*70}")
    print(f"  7. 滚动窗口稳定性 (2阶马尔可夫)")
    print(f"{'─'*70}")
    
    window = min(200, n // 5)
    if window >= 50:
        rolling = rolling_accuracy(labels, 2, window)
        if rolling:
            avg_r = sum(rolling) / len(rolling)
            min_r = min(rolling)
            max_r = max(rolling)
            std_r = math.sqrt(sum((r - avg_r)**2 for r in rolling) / len(rolling))
            
            print(f"    窗口大小: {window}")
            print(f"    均值: {avg_r:.1f}%, 最低: {min_r:.1f}%, 最高: {max_r:.1f}%")
            print(f"    标准差: {std_r:.1f}% → {'稳定' if std_r < 3 else '波动较大' if std_r < 5 else '不稳定'}")
            
            # 分段显示
            n_segments = min(6, len(rolling) // (window // 2))
            seg_size = len(rolling) // n_segments if n_segments > 0 else len(rolling)
            if n_segments > 1:
                print(f"    分段趋势:")
                for seg in range(n_segments):
                    start = seg * seg_size
                    end = min(start + seg_size, len(rolling))
                    seg_avg = sum(rolling[start:end]) / (end - start)
                    bar = '█' * int(seg_avg / 2) + '░' * (50 - int(seg_avg / 2))
                    print(f"      段{seg+1}: {seg_avg:5.1f}% [{bar[:30]}]")
    
    # ─── 8. 按星期/小时分析 ───
    print(f"\n{'─'*70}")
    print(f"  8. 时段分析 (2阶马尔可夫)")
    print(f"{'─'*70}")
    
    trans_2 = build_transition_matrix(labels, 2)
    
    # 按小时（4小时桶）
    hour_stats = defaultdict(lambda: [0, 0])  # [correct, total]
    for i in range(2, len(records)):
        if records[i]['direction'] == 0:
            continue
        prev2 = records[i-2]['direction']
        prev1 = records[i-1]['direction']
        if prev2 == 0 or prev1 == 0:
            continue
        
        state = ('UP' if prev2 == 1 else 'DOWN', 'UP' if prev1 == 1 else 'DOWN')
        counts = trans_2[state]
        if sum(counts.values()) == 0:
            continue
        pred = max(counts, key=counts.get)
        actual = 'UP' if records[i]['direction'] == 1 else 'DOWN'
        
        h = records[i]['dt'].hour
        bucket = f"{(h//4)*4:02d}:00-{(h//4)*4+3:02d}:59"
        
        hour_stats[bucket][1] += 1
        if actual == pred:
            hour_stats[bucket][0] += 1
    
    print(f"\n  4小时时段:")
    for period in sorted(hour_stats.keys()):
        c, t = hour_stats[period]
        if t >= 10:
            acc = c / t * 100
            bar = '█' * int(acc / 2) + '░' * (50 - int(acc / 2))
            print(f"    {period}: {acc:5.1f}% ({c:>4d}/{t:>4d}) [{bar[:25]}]")
    
    # 按星期
    weekday_stats = defaultdict(lambda: [0, 0])
    weekday_names = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    for i in range(2, len(records)):
        if records[i]['direction'] == 0:
            continue
        prev2 = records[i-2]['direction']
        prev1 = records[i-1]['direction']
        if prev2 == 0 or prev1 == 0:
            continue
        
        state = ('UP' if prev2 == 1 else 'DOWN', 'UP' if prev1 == 1 else 'DOWN')
        counts = trans_2[state]
        if sum(counts.values()) == 0:
            continue
        pred = max(counts, key=counts.get)
        actual = 'UP' if records[i]['direction'] == 1 else 'DOWN'
        
        wd = records[i]['dt'].weekday()
        weekday_stats[wd][1] += 1
        if actual == pred:
            weekday_stats[wd][0] += 1
    
    print(f"\n  星期:")
    for wd in range(7):
        c, t = weekday_stats[wd]
        if t >= 10:
            acc = c / t * 100
            print(f"    {weekday_names[wd]}: {acc:5.1f}% ({c:>4d}/{t:>4d})")
    
    # ─── 9. 波动率分层 ───
    print(f"\n{'─'*70}")
    print(f"  9. 波动幅度分层准确率 (2阶)")
    print(f"{'─'*70}")
    
    # 自动确定分位点
    abs_changes = sorted(abs(r['change_pct']) for r in records if r['direction'] != 0)
    if len(abs_changes) >= 20:
        p20 = abs_changes[int(len(abs_changes) * 0.2)]
        p40 = abs_changes[int(len(abs_changes) * 0.4)]
        p60 = abs_changes[int(len(abs_changes) * 0.6)]
        p80 = abs_changes[int(len(abs_changes) * 0.8)]
        
        bins = [(0, p20), (p20, p40), (p40, p60), (p60, p80), (p80, 999)]
        
        for lo, hi in bins:
            c_bin = 0; t_bin = 0
            for i in range(2, len(records)):
                r = records[i]
                if r['direction'] == 0:
                    continue
                if not (lo <= abs(r['change_pct']) < hi):
                    continue
                prev2 = records[i-2]['direction']
                prev1 = records[i-1]['direction']
                if prev2 == 0 or prev1 == 0:
                    continue
                
                state = ('UP' if prev2==1 else 'DOWN', 'UP' if prev1==1 else 'DOWN')
                counts = trans_2[state]
                if sum(counts.values()) == 0:
                    continue
                pred = max(counts, key=counts.get)
                actual = 'UP' if r['direction']==1 else 'DOWN'
                if actual == pred:
                    c_bin += 1
                t_bin += 1
            
            if t_bin >= 5:
                acc = c_bin / t_bin * 100
                print(f"    |chg| {lo:.3f}%-{hi:.3f}%: {acc:5.1f}% ({c_bin}/{t_bin})")
    
    # ─── 10. 总结 ───
    print(f"\n{'═'*70}")
    print(f"  总结")
    print(f"{'═'*70}")
    
    best = markov_backtest(labels, best_order)
    hc60 = high_confidence_backtest(labels, best_order, 60)
    
    print(f"""
    数据量: {n} 根有效K线 ({interval_name}, {days}天)
    
    最佳阶数: {best_order}阶
      全量准确率: {best['full_acc']:.1f}%
      前向验证(测试集): {best['test_acc']:.1f}%
      过拟合程度: {best['train_acc'] - best['test_acc']:+.1f}%
    
    高置信度(≥60%)出手:
      准确率: {hc60['acc']:.1f}%
      出手率: {hc60['hit_rate']:.0f}%
    """)
    
    # 保存CSV
    return labels, best_order


def save_results_csv(records, labels, interval_name, days):
    """保存回测数据到CSV"""
    filename = f"markov_backtest_{SYMBOL}_{interval_name}_{days}d.csv"
    filepath = os.path.join("data", filename)
    os.makedirs("data", exist_ok=True)
    
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['datetime', 'open', 'high', 'low', 'close', 'volume',
                        'direction', 'change_pct', 'label'])
        for r in records:
            if r['direction'] == 0:
                continue
            writer.writerow([
                r['dt'].strftime('%Y-%m-%d %H:%M'),
                r['open'], r['high'], r['low'], r['close'], r['volume'],
                r['direction'], f"{r['change_pct']:.6f}",
                'UP' if r['direction'] == 1 else 'DOWN'
            ])
    
    print(f"\n  数据已保存: {filepath}")
    return filepath


# ═══════════════════════════════════════════════════════
# 主程序
# ═══════════════════════════════════════════════════════

def main():
    print("╔══════════════════════════════════════════════════╗")
    print("║        马尔可夫链回测工具 v1.0                  ║")
    print("║        BTC/USDT · Binance                       ║")
    print("╚══════════════════════════════════════════════════╝")
    
    # 选择时间周期
    print("\n选择K线周期:")
    for k, v in INTERVAL_OPTIONS.items():
        print(f"  {k}. {v[0]}")
    
    interval_choice = input("\n请输入 (1/2): ").strip()
    if interval_choice not in INTERVAL_OPTIONS:
        interval_choice = '1'
    
    interval_name, interval_str, interval_min = INTERVAL_OPTIONS[interval_choice]
    
    # 选择时间范围
    print("\n选择回测时间范围:")
    for k, v in PERIOD_OPTIONS.items():
        print(f"  {k}. {v[0]} (~{v[1] * 24 * 60 // interval_min}根K线)")
    
    period_choice = input("\n请输入 (1/2/3): ").strip()
    if period_choice not in PERIOD_OPTIONS:
        period_choice = '1'
    
    period_name, days = PERIOD_OPTIONS[period_choice]
    
    print(f"\n开始拉取数据: {SYMBOL} {interval_name} 过去{days}天...")
    
    # 拉取数据
    raw = fetch_all_klines(SYMBOL, interval_str, days, interval_min)
    if not raw:
        print("错误: 未能获取数据，请检查网络连接")
        return
    
    records = parse_klines(raw)
    if len(records) < 50:
        print(f"错误: 数据太少 ({len(records)}根)，无法回测")
        return
    
    # 运行回测
    labels, best_order = print_report(records, interval_name, days)
    
    # 保存数据
    save_choice = input("\n是否保存数据到CSV? (y/n): ").strip().lower()
    if save_choice == 'y':
        save_results_csv(records, labels, interval_name, days)
    
    # 是否继续
    print("\n" + "─" * 50)
    again = input("是否再测其他周期? (y/n): ").strip().lower()
    if again == 'y':
        main()


if __name__ == '__main__':
    main()