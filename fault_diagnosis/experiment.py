"""Run frozen local classification baselines and target-only LoRA adaptation."""
import argparse
import json
from pathlib import Path
import random
import re
import time

from .data_audit import read_jsonl, write_json, write_jsonl, digest
from .modeling import CATEGORIES, prompt_ids, parse_output, visible_input


def json_args(args):
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}


def load_dataset(root):
    manifest = json.loads((root / 'freeze.json').read_text(encoding='utf-8'))
    for name, sha in manifest['sha256'].items():
        if digest((root / name).read_bytes()) != sha:
            raise ValueError('Frozen dataset changed: ' + name)
    rows = read_jsonl(root / 'dataset.jsonl')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Repeated case')
    groups = {}
    for row in rows:
        if row['category'] not in CATEGORIES or not row['training_approved']:
            raise ValueError('Unapproved target')
        if groups.setdefault(row['group'], row['split']) != row['split']:
            raise ValueError('Group leakage')
    return rows, manifest


def metrics(records):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
    y = [r['reference'] for r in records]
    pred = [r['prediction'] for r in records]
    p, recall, f1, support = precision_recall_fscore_support(y, pred, labels=list(CATEGORIES), zero_division=0)
    return dict(n=len(records), accuracy=float(accuracy_score(y, pred)), macro_f1=float(f1.mean()),
                per_class={c: dict(precision=float(p[i]), recall=float(recall[i]), f1=float(f1[i]), support=int(support[i])) for i, c in enumerate(CATEGORIES)},
                unknown_rate=sum(v == 'unknown' for v in pred)/len(pred),
                json_valid_rate=sum(r['json_valid'] for r in records)/len(records),
                errors=sum(bool(r.get('error')) for r in records),
                confusion_labels=[*CATEGORIES, 'unknown'],
                confusion_matrix=confusion_matrix(y, pred, labels=[*CATEGORIES, 'unknown']).tolist())


def rule_predict(text):
    compatibility = re.search(r'not support|unsupported|incompatib|no matching distribution|requires.*(?:sm[ _-]?\d|version|driver)|only.*support|built for.*driver', text, re.I)
    implementation = re.search(r'UnboundLocalError|referenced before assignment|NotImplementedError|illegal memory access|device-side assert|segmentation fault|data race|out.of.bounds', text, re.I)
    if bool(compatibility) == bool(implementation):
        return 'unknown'
    return 'compatibility' if compatibility else 'implementation'


def tokenizer_at(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)


def load_model(path, adapter=None, merge_adapter=False):
    import torch
    from transformers import AutoModelForCausalLM
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this registered experiment')
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                                torch_dtype=torch.float16, attn_implementation='sdpa')
    model.to('cuda')
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
        if merge_adapter:
            model = model.merge_and_unload(safe_merge=True)
    elif merge_adapter:
        raise ValueError('Merging requires an adapter')
    model.eval()
    return model


def generate(model, tokenizer, ids, **kwargs):
    import torch
    tensor = torch.tensor([ids], device='cuda')
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(input_ids=tensor, attention_mask=torch.ones_like(tensor),
                                max_new_tokens=32, do_sample=False, use_cache=True,
                                pad_token_id=tokenizer.eos_token_id, **kwargs)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return tokenizer.decode(output[0, len(ids):], skip_special_tokens=True), elapsed, int(output.shape[1] - len(ids))


def evaluate(args, rows, frozen):
    args.out.mkdir(parents=True, exist_ok=False)
    tokenizer = tokenizer_at(args.model)
    selected = [r for r in rows if r['split'] in args.splits.split(',')]
    if not selected:
        raise ValueError('No evaluation cases')
    model = None
    classifier = None
    if args.method == 'tfidf':
        from sklearn.pipeline import make_pipeline
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        train = [r for r in rows if r['split'] == 'train']
        classifier = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),
                                   LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000, random_state=42))
        classifier.fit([visible_input(tokenizer, r['input']) for r in train], [r['category'] for r in train])
        import joblib
        joblib.dump(classifier, args.out / 'tfidf.joblib')
    elif args.method == 'llm':
        import torch
        model = load_model(args.model, args.adapter)
        generate(model, tokenizer, prompt_ids(tokenizer, selected[0]['input'], args.input_mode))
        torch.cuda.reset_peak_memory_stats()
    records = []
    for row in selected:
        record = dict(id=row['id'], split=row['split'], group=row['group'], reference=row['category'])
        start = time.perf_counter()
        try:
            if model is not None:
                ids = prompt_ids(tokenizer, row['input'], args.input_mode)
                output, seconds, tokens = generate(model, tokenizer, ids)
                prediction, valid = parse_output(output)
                record.update(raw_output=output, input_tokens=len(ids), output_tokens=tokens, generate_seconds=seconds)
            else:
                visible = visible_input(tokenizer, row['input'])
                prediction = str(classifier.predict([visible])[0]) if classifier else rule_predict(visible)
                valid = True
            record.update(prediction=prediction, json_valid=valid)
        except Exception as exc:
            record.update(prediction='unknown', json_valid=False, error=f'{type(exc).__name__}: {exc}')
            if model is not None:
                torch.cuda.empty_cache()
        record['wall_seconds'] = time.perf_counter() - start
        records.append(record)
        write_jsonl(args.out / 'predictions.jsonl', records)
        print(args.method, len(records), '/', len(selected), row['id'], record['prediction'], flush=True)
    summary = {split: metrics([r for r in records if r['split'] == split]) for split in sorted({r['split'] for r in records})}
    write_json(args.out / 'metrics.json', summary)
    write_json(args.out / 'run.json', dict(args=json_args(args), freeze=frozen,
                                          peak_gpu_bytes=torch.cuda.max_memory_allocated() if model is not None else None))


def target_example(tokenizer, text, category):
    ids = prompt_ids(tokenizer, text, 'evidence')
    answer = tokenizer.encode(json.dumps({'category': category}, separators=(',', ':')), add_special_tokens=False)
    target = answer + [tokenizer.eos_token_id]
    if len(target) > 32:
        raise ValueError('Target exceeds registered generation budget')
    return ids + target, [-100] * len(ids) + target


def train(args, rows, frozen):
    import torch
    from peft import LoraConfig, get_peft_model
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(getattr(args, 'seed', 42))
    random.seed(getattr(args, 'seed', 42))
    tokenizer = tokenizer_at(args.model)
    model = load_model(args.model)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'], task_type='CAUSAL_LM', bias='none'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.train()
    train_rows = [r for r in rows if r['split'] == 'train']
    random.shuffle(train_rows)
    parameters = [p for p in model.parameters() if p.requires_grad]
    # Adam states and trainable adapters stay FP32; frozen base and autocast are FP16.
    for p in parameters:
        p.data = p.data.float()
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    logs = []
    start = time.perf_counter()
    update = 0
    batches = []
    for epoch in range(getattr(args, 'epochs', 1)):
        if epoch:
            random.shuffle(train_rows)
        batches.extend((epoch + 1, offset, train_rows[offset:offset+8]) for offset in range(0, len(train_rows), 8))
    for epoch, offset, batch in batches:
        losses = []
        for row in batch:
            ids, labels = target_example(tokenizer, row['input'], row['category'])
            x = torch.tensor([ids], device='cuda')
            y = torch.tensor([labels], device='cuda')
            with torch.autocast('cuda', dtype=torch.float16):
                loss = model(input_ids=x, attention_mask=torch.ones_like(x), labels=y, use_cache=False).loss
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            losses.append(float(loss.detach()))
            scaler.scale(loss / len(batch)).backward()
        scaler.unscale_(optimizer)
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0))
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        update += 1
        logs.append(dict(update=update, epoch=epoch, examples=(epoch-1)*len(train_rows)+offset+len(batch), loss=sum(losses)/len(losses),
                         grad_norm=norm, scale=scaler.get_scale(), skipped=scaler.get_scale()<old_scale,
                         seconds=time.perf_counter()-start, peak_gpu_bytes=torch.cuda.max_memory_allocated()))
        write_jsonl(args.out / 'train_log.jsonl', logs)
        print(json.dumps(logs[-1]), flush=True)
    model.save_pretrained(args.out / 'adapter', safe_serialization=True)
    write_json(args.out / 'run.json', dict(args=json_args(args), freeze=frozen, examples=len(train_rows), updates=update,
               epochs=getattr(args, 'epochs', 1), trainable_parameters=sum(p.numel() for p in parameters),
               seconds=time.perf_counter()-start, peak_gpu_bytes=torch.cuda.max_memory_allocated(),
               precision='FP16 frozen base + autocast; FP32 LoRA and optimizer', initial_grad_scale=1024,
               effective_updates=sum(not r['skipped'] for r in logs), target_only_loss=True))
    if all(r['skipped'] for r in logs):
        raise RuntimeError('No optimizer update succeeded; adapter is not a trained result')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['evaluate', 'train'])
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--method', choices=['rules', 'tfidf', 'llm'], default='llm')
    p.add_argument('--adapter')
    p.add_argument('--input-mode', choices=['raw', 'evidence'], default='evidence')
    p.add_argument('--splits', default='dev')
    p.add_argument('--learning-rate', type=float, choices=[1e-4, 5e-5], default=1e-4)
    p.add_argument('--epochs', type=int, choices=[1, 3], default=1)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    rows, frozen = load_dataset(args.data)
    (train if args.action == 'train' else evaluate)(args, rows, frozen)


if __name__ == '__main__':
    main()
