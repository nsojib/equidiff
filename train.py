"""
Usage:
Training:
python train.py --config-name=train_diffusion_lowdim_workspace
"""

import sys
# use line-buffering for both stdout and stderr
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import hydra
from omegaconf import OmegaConf
import pathlib
from equi_diffpo.workspace.base_workspace import BaseWorkspace
import json
import os 

max_steps = {
    'stack_d1': 400,
    'stack_three_d1': 400,
    'square_d2': 1200,
    'threading_d2': 400,
    'coffee_d2': 1200,
    'three_piece_assembly_d2': 500,
    'hammer_cleanup_d1': 500,
    'mug_cleanup_d1': 1200,
    'kitchen_d1': 3000,
    'nut_assembly_d0': 500,
    'pick_place_d0': 1000,
    'coffee_preparation_d1': 1200,
    'tool_hang': 700,
    'can': 800,
    'lift': 400,
    'square': 800,
    "real": 800,
}

def get_ws_x_center(task_name):
    if task_name.startswith('kitchen_') or task_name.startswith('hammer_cleanup_'):
        return -0.2
    else:
        return 0.

def get_ws_y_center(task_name):
    return 0.

OmegaConf.register_new_resolver("get_max_steps", lambda x: max_steps[x], replace=True)
OmegaConf.register_new_resolver("get_ws_x_center", get_ws_x_center, replace=True)
OmegaConf.register_new_resolver("get_ws_y_center", get_ws_y_center, replace=True)

# allows arbitrary python code execution in configs using the ${eval:''} resolver
OmegaConf.register_new_resolver("eval", eval, replace=True)

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath(
        'equi_diffpo','config'))
)
def main(cfg: OmegaConf):
    # resolve immediately so all the ${now:} resolvers
    # will use the same time.
    OmegaConf.resolve(cfg)
    cls = hydra.utils.get_class(cfg._target_)
    segs_toremove = {} 
    try:
        segments_toremove_file = cfg.segments_toremove_file
        if segments_toremove_file is None:
            segments_toremove_file=""
        
        if os.path.exists(segments_toremove_file):
            print('using segs file: ', segments_toremove_file)
            with open(segments_toremove_file, 'r') as f:
                data = json.load(f) 
            data = data['data']
            # segs_toremove=json.loads(data) 
            segs_toremove = data 
        else:
            print('No segs file found: ', segments_toremove_file)
            segs_toremove = {}  
        
        print(f"segs_toremove: {segs_toremove}") 

        if len(segs_toremove)>1:
            print('Fresh loading without cache...')
            cfg.task.dataset.use_cache = False
    except Exception as e:
        pass 

    workspace: BaseWorkspace = cls(cfg, segs_toremove=segs_toremove)
    workspace.run() 


if __name__ == "__main__": 
    main()


# THIS is S2I version (two files modified, require "marks" in dataset)

# see readme2.md

# python train.py --config-name="train_diffusion_unet" \
#     task_name="mug_cleanup_d1" \
#     dataset_path="/root/gib_mug_abs_s4_60_s2ie.hdf5" \
#     training.seed=42 \
#     training.num_epochs=401 \
#     n_demo=60


# python train.py --config-name="train_bc_rnn" \
#     task_name="square_d2" \
#     dataset_path="/home/ns/gib_dataset/gib_s4/abs_mi/gib_square_abs_s4_70_mi.hdf5" \
#     training.seed=42 \
#     training.num_epochs=401 \
#     n_demo=70 \
#     +training.inference_start_after=50