from dataclasses import dataclass, asdict
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import platform
import time
import numpy as np
import sklearn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
    precision_score, recall_score, f1_score, roc_auc_score, average_precision_score)
from sklearn.model_selection import StratifiedGroupKFold
from .data import read_samples, assign_groups
from .model import BackchannelClassifier


@dataclass
class TrainingConfig:
    data: Path
    output: Path
    sheet: str = '样本'
    seed: int = 42
    max_validation_false_pass_rate: float = 0.05


def evaluate(y, scores, predicted):
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0,1]).ravel()
    return {
        'samples': len(y), 'negatives': int(tn+fp), 'positives': int(tp+fn),
        'accuracy': float(accuracy_score(y,predicted)),
        'balanced_accuracy': float(balanced_accuracy_score(y,predicted)),
        'backchannel_precision': float(precision_score(y,predicted,zero_division=0)),
        'backchannel_recall': float(recall_score(y,predicted,zero_division=0)),
        'backchannel_f1': float(f1_score(y,predicted,zero_division=0)),
        'false_pass_rate': float(fp/(fp+tn)),
        'false_interrupt_rate': float(fn/(fn+tp)),
        'roc_auc': float(roc_auc_score(y,scores)),
        'average_precision': float(average_precision_score(y,scores)),
        'confusion_matrix': {'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)},
    }


def write_csv(path, rows, columns):
    with path.open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=columns,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)


class ModelTrainer:
    def __init__(self, config: TrainingConfig):
        self.config=config

    def split(self, labels, groups):
        outer=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=self.config.seed)
        remaining,test=next(outer.split(np.zeros(len(labels)),labels,groups))
        inner=StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=self.config.seed+1)
        train_local,val_local=next(inner.split(np.zeros(len(remaining)),labels[remaining],groups[remaining]))
        splits={'train':remaining[train_local], 'validation':remaining[val_local], 'test':test}
        sets=[set(groups[idx]) for idx in splits.values()]
        assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
        if any(len(set(labels[idx]))!=2 for idx in splits.values()):
            raise ValueError('固定分组划分后某个集合缺少一种标签；请补充数据，不要根据测试成绩反复换 seed')
        return splits

    def run(self):
        cfg=self.config
        if not 0 <= cfg.max_validation_false_pass_rate < 1:
            raise ValueError('误放行率上限需在 [0,1)')
        if cfg.output.exists():
            raise FileExistsError(f'输出目录已存在，请换目录：{cfg.output}')
        rows,quality=read_samples(cfg.data,cfg.sheet)
        y=np.array([r['target'] for r in rows]);groups=np.array(assign_groups(rows))
        splits=self.split(y,groups)
        texts=[r['text'] for r in rows]
        model=BackchannelClassifier(seed=cfg.seed)
        start=time.perf_counter()
        model.fit([texts[i] for i in splits['train']],y[splits['train']])
        fit_seconds=time.perf_counter()-start
        # Vectorizer and classifier fit ONLY the training partition.
        scores=model.scores(texts)
        vectors=model.estimator['tfidf'].transform([r['normalized_text'] for r in rows])
        known=vectors.getnnz(axis=1)>0
        val=splits['validation']
        # Validation-only threshold selection. Always-reject is an explicit fallback.
        candidates=sorted(set([0.5,1.000001,*scores[val].tolist()]))
        sweep=[]
        for threshold in candidates:
            metric=evaluate(y[val],scores[val],((scores[val]>=threshold)&known[val]).astype(int))
            sweep.append({'threshold':threshold,**metric})
        eligible=[m for m in sweep if m['false_pass_rate'] <= cfg.max_validation_false_pass_rate]
        best=max(eligible,key=lambda m:(m['backchannel_recall'],m['backchannel_precision'],m['threshold']))
        model.threshold=best['threshold']
        predicted=model.predict(texts)
        default=((scores>=0.5)&known).astype(int)
        majority=int(Counter(y[splits['train']].tolist()).most_common(1)[0][0])
        metrics={name:{'group_count':len(set(groups[idx])),
            'selected_threshold':evaluate(y[idx],scores[idx],predicted[idx]),
            'default_0_5':evaluate(y[idx],scores[idx],default[idx]),
            'always_interrupt':evaluate(y[idx],np.zeros(len(idx)),np.zeros(len(idx),dtype=int)),
            'train_majority_baseline':evaluate(y[idx],np.full(len(idx),majority),np.full(len(idx),majority))}
            for name,idx in splits.items()}
        # Warm, batch=1 end-to-end latency: normalization + vectorization + inference.
        probe=[texts[i] for i in splits['test']]
        for text in probe[:20]:model.predict([text])
        timings=[]
        for i in range(500):
            start=time.perf_counter_ns();model.predict([probe[i%len(probe)]])
            timings.append((time.perf_counter_ns()-start)/1e6)
        cfg.output.mkdir(parents=True)
        model.save(cfg.output/'model.joblib')
        reloaded=BackchannelClassifier.load(cfg.output/'model.joblib')
        assert np.array_equal(reloaded.predict(texts),predicted)
        report={
            'model':'char TF-IDF (1–4) + LogisticRegression C=1, balanced',
            'config':{**asdict(cfg),'data':str(cfg.data.resolve()),'output':str(cfg.output.resolve())},
            'data_sha256':hashlib.sha256(cfg.data.read_bytes()).hexdigest(),
            'data_quality':quality,'total_samples':len(rows),'independent_groups':len(set(groups)),
            'threshold':model.threshold,'threshold_selection':'validation only: maximize recall subject to empirical false_pass_rate <= cap; tie-break precision then higher threshold',
            'fit_seconds':fit_seconds,'model_bytes':(cfg.output/'model.joblib').stat().st_size,
            'latency_batch1_ms':{'median':float(np.median(timings)),'p95':float(np.percentile(timings,95)),'repetitions':len(timings),'warm':True},
            'environment':{'python':platform.python_version(),'sklearn':sklearn.__version__,'platform':platform.platform(),'machine':platform.machine()},
            'metrics':metrics,
            'limitations':['合成数据、未复核标签；不代表线上真实 STT 效果',
                '分组减少改写/前缀泄露，但常用词与类别仍可共享；缺少独立真实来源测试集',
                '5% 仅是验证集经验约束，不是线上误放行率保证',
                'scores 为未做独立概率校准的分类分数',
                '仅适用于 bot 播放期间；空输入和完全未见字符默认打断'],
        }
        (cfg.output/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        predictions=[]
        for name,indices in splits.items():
            for i in indices:
                predictions.append({**rows[i],'split':name,'split_group':groups[i],
                    'score':float(scores[i]),'prediction':int(predicted[i]),'correct':bool(predicted[i]==y[i])})
        columns=['id','text','target','prediction','score','correct','split','split_group','group_id',
                 'utterance_id','category','stt_stage','difficulty','label_origin','review_status']
        write_csv(cfg.output/'predictions.csv',predictions,columns)
        write_csv(cfg.output/'test_errors.csv',[r for r in predictions if r['split']=='test' and not r['correct']],columns)
        write_csv(cfg.output/'threshold_search.csv',sweep,['threshold','accuracy','backchannel_precision','backchannel_recall','backchannel_f1','false_pass_rate'])
        names=model.estimator['tfidf'].get_feature_names_out()
        weights=model.estimator['classifier'].coef_[0]
        feature_rows=[{'ngram':str(names[i]),'weight':float(weights[i])} for i in np.argsort(weights)]
        write_csv(cfg.output/'feature_weights.csv',feature_rows,['ngram','weight'])
        category_metrics=[]
        for category in sorted({r.get('category','') for r in rows}):
            subset=[r for r in predictions if r['split']=='test' and r.get('category','')==category]
            if subset:category_metrics.append({'category':category,'samples':len(subset),'errors':sum(not r['correct'] for r in subset),
                                              'false_pass':sum(r['target']==0 and r['prediction']==1 for r in subset)})
        write_csv(cfg.output/'test_categories.csv',category_metrics,['category','samples','errors','false_pass'])
        self.write_report(report)
        return report

    def write_report(self, report):
        cfg=self.config;test=report['metrics']['test']['selected_threshold']
        fmt=lambda x:f'{x:.2%}'
        lines=['# Backchannel 小模型训练结果','',
               '标签：1=允许 bot 继续，0=打断。仅 text 进入模型，category/reason 等标注信息不作为特征。','',
               '**这是合成、尚未人工复核数据上的冷启动基线，不是线上效果评估。**','',
               f"输入 {report['total_samples']} 条，{report['independent_groups']} 个独立连通组；人工标签 {report['data_quality']['human_labeled']} 条。",
               f"模型：{report['model']}。选定阈值 {report['threshold']:.6f}。",'',
               '| 集合 | 条数 | TN | FP | FN | TP | 准确率 | 放行精确率 | 附和放行率 | 误放行率 |',
               '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name,data in report['metrics'].items():
            m=data['selected_threshold'];c=m['confusion_matrix']
            lines.append(f"| {name} | {m['samples']} | {c['tn']} | {c['fp']} | {c['fn']} | {c['tp']} | {fmt(m['accuracy'])} | {fmt(m['backchannel_precision'])} | {fmt(m['backchannel_recall'])} | {fmt(m['false_pass_rate'])} |")
        lines+=['','## 独立测试集对照','',
                '| 决策 | 准确率 | 放行精确率 | 附和放行率 | 误放行率 |','|---|---:|---:|---:|---:|']
        for key in ['selected_threshold','default_0_5','always_interrupt','train_majority_baseline']:
            m=report['metrics']['test'][key]
            lines.append(f"| {key} | {fmt(m['accuracy'])} | {fmt(m['backchannel_precision'])} | {fmt(m['backchannel_recall'])} | {fmt(m['false_pass_rate'])} |")
        lines+=['','## 指标定义','',
            '- FP：应打断却被放行。误放行率 = FP / 所有应打断样本。',
            '- 放行精确率 = TP / 所有被放行样本；附和放行率 = TP / 所有附和样本。',
            '- FN：附和被打断。TN/FP/FN/TP 均以 label=1 为正类。',
            '- TF-IDF 只在 train 上拟合；固定 seed 的两级 StratifiedGroupKFold 约 60/20/20 划分。',
            '- group_id、utterance_id 和规范化后相同文本按连通组隔离；不精确保证每个集合的条数比例。',
            '- 阈值只看 validation，模型未使用 validation/test 重新拟合；test 仅做最终报告。',
            f"- 验证集误放行率上限设为 {fmt(cfg.max_validation_false_pass_rate)}；在满足约束的候选中优先最大化附和召回。",'',
            '## 性能与限制','',
            f"- 拟合耗时：{report['fit_seconds']:.3f} 秒；模型文件：{report['model_bytes']/1024:.1f} KiB。",
            f"- 热态、单条完整推理：中位数 {report['latency_batch1_ms']['median']:.3f} ms，P95 {report['latency_batch1_ms']['p95']:.3f} ms，500 次。",
            '- 延迟包含规范化、TF-IDF 和模型预测，不包含 STT、网络和进程冷启动；与真实服务并发延迟不同。']
        lines += [f'- {warning}。' for warning in report['limitations']]
        if report['threshold']>1:lines+=['- 选中的策略是全部拒绝放行：当前验证数据不足以支持在约束下放行附和。']
        lines+=['','## 文件','',
            '- model.joblib：训练好的模型和选定阈值。',
            '- metrics.json：完整指标、环境、输入 SHA256 和配置。',
            '- predictions.csv：全部集合分配和逐条预测。',
            '- test_errors.csv / test_categories.csv：独立测试错例及类别统计。',
            '- threshold_search.csv：验证集阈值搜索。',
            '- feature_weights.csv：特征权重，正值支持放行，负值支持打断。']
        with (cfg.output/'test_errors.csv').open(encoding='utf-8-sig',newline='') as file:
            errors=list(csv.DictReader(file))
        false_pass=[r['text'] for r in errors if r['target']=='0']
        false_interrupt=[r['text'] for r in errors if r['target']=='1']
        lines+=['','## 本次测试错例观察','',
                '- 误放行文本：'+('；'.join(false_pass) if false_pass else '无')+'。',
                '- 漏放行文本：'+('；'.join(false_interrupt) if false_interrupt else '无')+'。',
                '- 这轮保留独立测试隔离，没有根据这些错例调整模型或阈值。',
                '- 下一步需扩大真实 STT 与转折/否定难例，优先人工审核边界标签，再用新的独立测试集验证。']
        (cfg.output/'metrics.md').write_text('\n'.join(lines)+'\n')

