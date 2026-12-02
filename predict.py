import argparse
import json
from pathlib import Path
from bcmodel import BackchannelClassifier

parser=argparse.ArgumentParser(description='预测用户插话能否忽略')
parser.add_argument('--model',type=Path,required=True)
parser.add_argument('texts',nargs='+')
args=parser.parse_args()
model=BackchannelClassifier.load(args.model)
for text,score,label in zip(args.texts,model.scores(args.texts),model.predict(args.texts)):
    print(json.dumps({'text':text,'score':float(score),'label':int(label),
                      'action':'continue' if label else 'interrupt','threshold':model.threshold},ensure_ascii=False))

