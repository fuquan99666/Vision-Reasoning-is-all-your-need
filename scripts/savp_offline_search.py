"""Preview R1 and matched question-only search at the frozen E2 signal. No scoring."""
import json
from pathlib import Path
from collections import Counter

from PIL import Image, ImageDraw
from tokenizers import Tokenizer
from transformers import AutoProcessor

from scripts.savp_gate_dev45 import CONFIG, keyed, read
from scripts.savp_splits import DATA, OUT, splits
from vreason.config import load_experiment_config
from vreason.savp.evidence import QuestionEvidenceParser
from vreason.savp.evidence_query import request_for
from vreason.savp.reground import reground
from vreason.savp.retrieval import EvidenceRetriever, Proposal
from vreason.savp.static_pool import CropPlan, EvidenceCropPlanner


def main():
    cfg = load_experiment_config(CONFIG)
    proc = AutoProcessor.from_pretrained('models/Qwen3-VL-8B-Thinking')
    planner = EvidenceCropPlanner(cfg, proc.image_processor)
    tokenizer = Tokenizer.from_file('models/Qwen3-VL-8B-Thinking/tokenizer.json')
    expert = EvidenceRetriever(cfg.savp)
    groups, samples = splits()
    static = keyed([r for r in read(DATA/'paired_full/records.jsonl') if r['condition']=='savp_static'])
    folder = OUT/'offline_roles'
    folder.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with (folder/'audit.jsonl').open('w') as f:
        for key in groups['search']:
            row = static[key]
            t = row['first_spike']['prediction_step']
            prefix = tokenizer.decode(row['decoded_ids'][:t])
            spec = QuestionEvidenceParser().parse(row['question'])
            raw = row['crop_plan']
            plan = CropPlan(**{**raw, 'image_size': tuple(raw['image_size']),
                               'selected': tuple(Proposal(**p) for p in raw['selected'])})
            path = Path(cfg.savp.retrieval_dir)/'cache'/(row['retrieval_key']+'.json')
            candidates = [Proposal(**r) for r in json.loads(path.read_text())['candidates']]
            with Image.open(Path(cfg.diag.image_root)/samples[key]['image']) as img:
                image = img.convert('RGB')
            for mode in ('search','r1'):
                req = request_for(spec, row['question'], prefix, static=mode=='search')
                new, trace = reground(expert, planner, image, spec, plan, candidates, req)
                counts[mode, trace['reason']] += 1
                f.write(json.dumps(dict(id=key, mode=mode, committed=t, prefix=prefix, **trace))+'\n')
                f.flush()
                if new:
                    preview = image.copy()
                    draw = ImageDraw.Draw(preview)
                    if plan.box:
                        draw.rectangle(plan.box, outline='red', width=5)
                    draw.rectangle(new.box, outline='lime', width=5)
                    preview.thumbnail((950,700))
                    preview.save(folder/f'{key}_{mode}.jpg', quality=92)
                    new.slot(image).crop_img.save(folder/f'{key}_{mode}.png')
            print(key, counts, flush=True)


if __name__ == '__main__':
    main()
