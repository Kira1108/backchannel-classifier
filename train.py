from pathlib import Path
import argparse
from datetime import datetime
from bcmodel.trainer import TrainingConfig,ModelTrainer


def main():
    parser=argparse.ArgumentParser(description='训练字符 n-gram Backchannel 分类器')
    parser.add_argument('--data',type=Path,default=Path(__file__).parent/'data.xlsx')
    parser.add_argument('--output',type=Path,default=None)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--max-false-pass-rate',type=float,default=.05)
    args=parser.parse_args()
    output=args.output or Path(__file__).parent/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S')
    result=ModelTrainer(TrainingConfig(args.data,output,seed=args.seed,
        max_validation_false_pass_rate=args.max_false_pass_rate)).run()
    print('结果目录：',output.resolve())
    print('测试指标：',result['metrics']['test']['selected_threshold'])


if __name__=='__main__':main()

