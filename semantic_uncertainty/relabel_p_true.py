"""p(True) few-shot 예시의 A/B 라벨을 LLM 판정자로 다시 붙이고 p_false를 다시 계산한다.

--stage=label : 판정 모델(Qwen)로 예시 라벨을 바꿔 experiment_details.pkl에 저장
--stage=score : 생성 모델(Llama)로 validation 문항의 p_false를 다시 계산
두 모델이 한 GPU에 같이 안 올라가므로 따로 실행한다. 둘 다 --dir 안의 파일을 직접 고친다.
"""
import argparse
import logging
import pickle

import numpy as np
from tqdm import tqdm

from uncertainty.data.data_utils import load_ds
from uncertainty.models.huggingface_models import HuggingfaceModel
from uncertainty.uncertainty_measures import p_true as p_true_utils
from uncertainty.utils import utils

logging.basicConfig(level=logging.INFO)
MARKER = 'The possible answer is:'


def load(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def dump(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f)


def stage_label(args):
    path = f'{args.dir}/experiment_details.pkl'
    details = load(path)
    a = details['args']
    train_dataset, _ = load_ds(
        a.dataset, add_options=a.use_mc_options, seed=a.random_seed)
    judge = HuggingfaceModel(
        args.judge_model, stop_sequences='default', max_new_tokens=30)

    old_prompt = details['p_true_few_shot_prompt']
    parts = old_prompt.split(MARKER)  # 예시 n개면 조각은 n+1개
    new_prompt = parts[0]
    for k in range(len(parts) - 1):
        idx = details['p_true_indices'][k]
        resp = details['p_true_responses'][idx]
        assert parts[k + 1][:2] in (' A', ' B'), 'unexpected prompt format'
        label = utils.model_based_metric(
            resp['most_likely_response'], train_dataset[idx], judge)
        logging.info('example %d: old=%s new=%s', k, parts[k + 1][:2], label)
        resp['is_correct'] = label
        new_prompt += MARKER + (' A' if label else ' B') + parts[k + 1][2:]

    details['p_true_few_shot_prompt_original'] = old_prompt
    details['p_true_few_shot_prompt'] = new_prompt
    dump(details, path)


def stage_score(args):
    details = load(f'{args.dir}/experiment_details.pkl')
    a = details['args']
    model = utils.init_model(a)
    generations = load(f'{args.dir}/validation_generations.pkl')

    p_trues = []
    for entry in tqdm(generations.values()):
        p_trues.append(p_true_utils.calculate_p_true(
            model, entry['question'], entry['most_likely_answer']['response'],
            [r[0] for r in entry['responses']],
            details['p_true_few_shot_prompt'], hint=a.p_true_hint))

    path = f'{args.dir}/uncertainty_measures.pkl'
    results = load(path)
    results['uncertainty_measures'] = {
        'p_false': [1 - p for p in p_trues],
        'p_false_fixed': [1 - np.exp(p) for p in p_trues],
    }
    dump(results, path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', required=True, choices=['label', 'score'])
    parser.add_argument('--dir', required=True)
    parser.add_argument('--judge_model', default='Qwen3-32B')
    args = parser.parse_args()
    {'label': stage_label, 'score': stage_score}[args.stage](args)