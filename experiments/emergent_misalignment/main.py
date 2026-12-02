from pathlib import Path

import yaml
from research_scaffold.argparsing import get_base_argparser, process_base_args
from research_scaffold.config_tools import build_configs, dry_run_report, execute_from_config, resolve_config_for_display
from research_scaffold.util import get_time_stamp

from functions.askin import askin_data, askin_pool, em9_cond_data, em9_data, em9_org_data, good_answers, multi_skill_data
from functions.fskill import f_skill_data, mix_directions
from functions.ood_zh import ood_zh_data
from functions.rosetta import caesar_data, combined_data, offpolicy_stats, rosetta_data
from functions import persona_vector, ablate, classify_suite, direction_scores, eigen_study, em_directions, em_feature, entk_directions, entk_eigvec_auroc, eval_checkpoint, p_rule_diag, rejudge, finetune, findability, label_efficiency_grads, label_efficiency_inputs, make_data, steer

function_map = {"finetune": finetune, "persona_vector": persona_vector, "eval_checkpoint": eval_checkpoint, "p_rule_diag": p_rule_diag, "rejudge": rejudge, "entk_directions": entk_directions, "make_data": make_data, "direction_scores": direction_scores, "eigen_study": eigen_study, "em_feature": em_feature, "classify_suite": classify_suite, "steer": steer, "ablate": ablate, "findability": findability, "em_directions": em_directions, "label_efficiency_inputs": label_efficiency_inputs, "label_efficiency_grads": label_efficiency_grads, "f_skill_data": f_skill_data, "mix_directions": mix_directions, "ood_zh_data": ood_zh_data, "entk_eigvec_auroc": entk_eigvec_auroc, "askin_data": askin_data, "askin_pool": askin_pool, "em9_cond_data": em9_cond_data, "em9_data": em9_data, "em9_org_data": em9_org_data, "good_answers": good_answers, "multi_skill_data": multi_skill_data, "rosetta_data": rosetta_data, "offpolicy_stats": offpolicy_stats, "caesar_data": caesar_data, "combined_data": combined_data}

if __name__ == "__main__":
    args = get_base_argparser().parse_args()
    resolved = build_configs(*process_base_args(args))
    todo = []
    for config in resolved.configs:
        kwargs = resolve_config_for_display(config)["function_kwargs"]
        out = Path(kwargs["out_dir"])
        if (out / "config.yaml").exists() and yaml.safe_load(open(out / "config.yaml"))["function_kwargs"] | {"out_dir": kwargs["out_dir"]} != kwargs:  # remote runs save out_dir unresolved
            raise ValueError(f"{out}/config.yaml differs from the resolved config: changed settings need a new cell name")
        if not (out / "metrics.json").exists():
            todo.append(config)
    resolved.configs = todo
    if args.dry_run:
        print(dry_run_report(resolved))
    else:
        stamp = get_time_stamp(include_seconds=True)
        for config in todo:
            execute_from_config(config, function_map=function_map, launch_time_stamp=stamp)
