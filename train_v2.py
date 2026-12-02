"""Validation-only bounded search; fixed v1 split, retained test for comparison."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import platform
import numpy as np
import sklearn
from bcmodel.data import read_samples,assign_groups
from bcmodel.model import BackchannelClassifier
from bcmodel.model_v2 import BackchannelClassifierV2
from bcmodel.trainer import evaluate,write_csv


def select_threshold(y,scores,known,cap):
    best=None
    for threshold in sorted(set([.5,1.000001,*scores.tolist()])):
        predicted=((scores>=threshold)&known).astype(int)
        # Keep the threshold search light; detailed metrics only for the winner.
        fp=int(np.sum((y==0)&(predicted==1)));tp=int(np.sum((y==1)&(predicted==1)))
        fpr=fp/int(np.sum(y==0));recall=tp/int(np.sum(y==1));precision=tp/max(1,tp+fp)
        if fpr<=cap:
            key=(recall,precision,threshold)
            if best is None or key>best[0]:best=(key,threshold)
    threshold=best[1]
    return threshold,evaluate(y,scores,((scores>=threshold)&known).astype(int))


def run(data,output,baseline,cap):
    if output.exists():raise FileExistsError(output)
    old=json.loads((baseline/'metrics.json').read_text())
    if hashlib.sha256(data.read_bytes()).hexdigest()!=old['data_sha256']:
        raise ValueError('输入数据已改变；当前 v2 比较要求使用 v1 的相同数据和划分')
    rows,quality=read_samples(data)
    with (baseline/'predictions.csv').open(encoding='utf-8-sig') as file:
        assignments={r['id']:r['split'] for r in csv.DictReader(file)}
    if set(assignments)!={r['id'] for r in rows}:raise ValueError('样本 ID 与 v1 不一致')
    splits={name:np.array([i for i,r in enumerate(rows) if assignments[r['id']]==name])
            for name in ('train','validation','test')}
    groups=np.array(assign_groups(rows));texts=[r['text'] for r in rows];y=np.array([r['target'] for r in rows])
    group_sets=[set(groups[idx]) for idx in splits.values()]
    assert not(group_sets[0]&group_sets[1] or group_sets[0]&group_sets[2] or group_sets[1]&group_sets[2])
    train=splits['train'];val=splits['validation']
    search=[];best=None;start=time.perf_counter()
    # Fixed 16 candidates. No test score computed inside this loop.
    for structure in (False,True):
        for binary in (False,True):
            for C in (.3,1.,3.,10.):
                model=BackchannelClassifierV2(C=C,structure=structure,binary=binary)
                model.fit([texts[i] for i in train],y[train])
                scores=model.scores([texts[i] for i in val])
                known=model.known([texts[i] for i in val])
                threshold,metrics=select_threshold(y[val],scores,known,cap)
                model.threshold=threshold
                candidate={**model.config,'threshold':threshold,**metrics}
                search.append(candidate)
                key=(metrics['backchannel_recall'],metrics['backchannel_precision'],metrics['average_precision'],-C)
                if best is None or key>best[0]:best=(key,model,candidate)
    model=best[1];selection_seconds=time.perf_counter()-start
    scores=model.scores(texts);pred=model.predict(texts)
    metrics={name:evaluate(y[idx],scores[idx],pred[idx]) for name,idx in splits.items()}
    timings=[];probe=[texts[i] for i in splits['test']]
    for text in probe[:20]:model.predict([text])
    for i in range(500):
        start=time.perf_counter_ns();model.predict([probe[i%len(probe)]])
        timings.append((time.perf_counter_ns()-start)/1e6)
    output.mkdir(parents=True);model.save(output/'model.joblib')
    assert np.array_equal(BackchannelClassifier.load(output/'model.joblib').predict(texts),pred)
    predictions=[]
    for name,indices in splits.items():
        for i in indices:
            predictions.append({**rows[i],'split':name,'split_group':groups[i],
                'prediction':int(pred[i]),'score':float(scores[i]),'correct':bool(pred[i]==y[i])})
    columns=['id','text','target','prediction','score','correct','split','split_group','category','stt_stage']
    write_csv(output/'predictions.csv',predictions,columns)
    write_csv(output/'test_errors.csv',[r for r in predictions if r['split']=='test' and not r['correct']],columns)
    write_csv(output/'validation_search.csv',search,['C','structure','binary','threshold','backchannel_precision','backchannel_recall','false_pass_rate','accuracy','average_precision'])
    names=model.estimator['features'].get_feature_names_out();weights=model.estimator['classifier'].coef_[0]
    write_csv(output/'feature_weights.csv',[dict(feature=str(names[i]),weight=float(weights[i])) for i in np.argsort(weights)],['feature','weight'])
    report=dict(version='v2',data_sha256=old['data_sha256'],data_quality=quality,
        split_policy='exact v1 sample assignments; all vectorizers fit train only; 16 candidates and threshold selected on validation only',
        caveat='v1 test errors were already inspected before v2 design; test results are iterative comparison, not a fresh blind estimate',
        selected_candidate=best[2],validation_false_pass_cap=cap,metrics=metrics,
        v1_metrics={name:old['metrics'][name]['selected_threshold'] for name in splits},
        selection_seconds=selection_seconds,model_bytes=(output/'model.joblib').stat().st_size,
        latency_batch1_ms=dict(median=float(np.median(timings)),p95=float(np.percentile(timings,95)),repetitions=500),
        environment=dict(python=platform.python_version(),sklearn=sklearn.__version__,machine=platform.machine()))
    (output/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    fmt=lambda x:f'{x:.2%}'
    lines=['# Backchannel v2 优化结果','',
        '改动：增加可学习的前后缀与长度特征，比较 TF-IDF / 二值词频与正则强度。没有硬编码测试短语或改标签。',
        '保留 v1 训练/验证/测试划分，16 个候选仅按验证集选择；最终模型仍只拟合训练集。',
        '**v1 测试错例已在设计 v2 前看过，所以同测试集结果仅用于迭代比较，不是新的盲测。数据仍全为未复核合成样本。**','',
        f'选定配置：`{model.config}`，阈值 {model.threshold:.6f}。','',
        '| 版本/集合 | 样本 | 准确率 | 放行精确率 | 附和召回率 | 误放行率 | TN / FP / FN / TP |',
        '|---|---:|---:|---:|---:|---:|---|']
    for name in splits:
        for version,m in [('v1',report['v1_metrics'][name]),('v2',metrics[name])]:
            c=m['confusion_matrix']
            lines.append(f"| {version} {name} | {m['samples']} | {fmt(m['accuracy'])} | {fmt(m['backchannel_precision'])} | {fmt(m['backchannel_recall'])} | {fmt(m['false_pass_rate'])} | {c['tn']} / {c['fp']} / {c['fn']} / {c['tp']} |")
    test_errors=[r for r in predictions if r['split']=='test' and not r['correct']]
    lines+=['','## 速度与体积','',f"- 模型 {report['model_bytes']/1024:.1f} KiB；热态单条推理中位数 {report['latency_batch1_ms']['median']:.3f} ms，P95 {report['latency_batch1_ms']['p95']:.3f} ms。", 
        '- 包含规范化、特征提取及分类，不包含 STT、网络、冷启动；500 次，batch=1。','',
        '## 测试错例','',
        '- 误放行：'+('；'.join(r['text'] for r in test_errors if r['target']==0) or '无')+'。',
        '- 漏放行：'+('；'.join(r['text'] for r in test_errors if r['target']==1) or '无')+'。','',
        '## 边界与后续','',
        '- 验证集 5% 经验误放行约束不保证测试或线上误放行率；稀疏合成样本无法覆盖所有否定/转折。',
        '- 空文本和完全未知字符默认打断；已知字符的新组合仍可能误放行。',
        '- 用真实 STT 和人工审核样本建立新独立测试集后再决定是否上线。',
        '- 原始 v1 模型和数据文件未覆盖。当前分数不是经过独立校准的概率。']
    (output/'metrics.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(output=str(output),selected=best[2],test=metrics['test']),ensure_ascii=False,indent=2))


if __name__=='__main__':
    root=Path(__file__).parent
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=root/'data.xlsx')
    parser.add_argument('--output',type=Path,default=root/'runs/optimized_v2')
    parser.add_argument('--baseline',type=Path,default=root/'runs/baseline_v1')
    parser.add_argument('--max-false-pass-rate',type=float,default=.05)
    args=parser.parse_args()
    if not 0<=args.max_false_pass_rate<1:parser.error('误放行约束需在 [0,1)')
    run(args.data,args.output,args.baseline,args.max_false_pass_rate)
