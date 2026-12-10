"""저장된 생성 결과(pkl)의 `accuracy`를 LLM 판정자로 다시 채운다."""
import argparse
import logging
import os
import pickle
import shutil

from tqdm import tqdm

from uncertainty.models.huggingface_models import HuggingfaceModel
from uncertainty.utils import utils

logging.basicConfig(level=logging.INFO)


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    judge = HuggingfaceModel(
        args.judge_model, stop_sequences='default', max_new_tokens=30)

    for split in ['train', 'validation']:
        with open(f'{args.in_dir}/{split}_generations.pkl', 'rb') as f:
            generations = pickle.load(f)

        for entry in tqdm(generations.values(), desc=split):
            answer = entry['most_likely_answer']
            answer['accuracy_before'] = answer['accuracy']  # 기존 값 보관
            answer['accuracy'] = utils.model_based_metric(
                answer['response'], entry, judge)

        with open(f'{args.out_dir}/{split}_generations.pkl', 'wb') as f:
            pickle.dump(generations, f)

    # 나머지 파일은 그대로 복사한다.
    for name in ['experiment_details.pkl', 'uncertainty_measures.pkl']:
        shutil.copy(f'{args.in_dir}/{name}', f'{args.out_dir}/{name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--in_dir', required=True)
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--judge_model', default='Qwen3-32B')
    main(parser.parse_args())