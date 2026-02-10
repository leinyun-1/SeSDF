import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
ROOT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import json
import pathlib
import torch

from lib.options import BaseOptions
from lib.train_util import gen_mesh
from lib.data import TrainDataset
from lib.data.TrainDataset_1129 import TrainDataset_1129
from lib.model import HGPIFuNet


opt = BaseOptions().parse()


def _load_config(path):
    if path is None:
        return {}
    path = pathlib.Path(path)
    if not path.exists():
        raise FileNotFoundError(f'Config not found: {path}')
    ext = path.suffix.lower()
    if ext in ('.yaml', '.yml'):
        try:
            import yaml
        except Exception as e:
            raise ImportError('PyYAML is required to load yaml config files.') from e
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    raise ValueError('Only .yml/.yaml config files are supported.')


def _apply_config(opt, cfg):
    if not cfg:
        return opt
    alias = {}
    items = []
    keys_set = set()
    for k, v in cfg.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                items.append((kk, vv))
                keys_set.add(kk)
        else:
            items.append((k, v))
            keys_set.add(k)
    for k, v in items:
        k = alias.get(k, k)
        if hasattr(opt, k):
            setattr(opt, k, v)
    # keep gpu_ids in sync if only gpu_id is set in config
    if 'gpu_id' in keys_set and 'gpu_ids' not in keys_set:
        opt.gpu_ids = str(opt.gpu_id)
    if hasattr(opt, 'gpu_ids') and isinstance(opt.gpu_ids, int):
        opt.gpu_ids = str(opt.gpu_ids)
    return opt


opt = _apply_config(opt, _load_config(opt.config))


def _squeeze_batch(tensor):
    if tensor is None:
        return tensor
    if hasattr(tensor, 'dim') and tensor.dim() > 0 and tensor.shape[0] == 1:
        return tensor[0]
    return tensor


class Evaluator:
    def __init__(self, opt, projection_mode='orthogonal'):
        self.opt = opt

        # Allow using test_folder_path as an alias of dataroot for eval.
        if self.opt.test_folder_path is not None:
            self.opt.dataroot = self.opt.test_folder_path
            self.opt.dataroot_512 = self.opt.test_folder_path

        # set cuda
        self.cuda = torch.device('cuda:%d' % opt.gpu_id) if torch.cuda.is_available() else torch.device('cpu')

        # create net
        self.netG = HGPIFuNet(opt, projection_mode).to(device=self.cuda)
        print('Using Network: ', self.netG.name)

        if opt.load_netG_checkpoint_path is None:
            raise ValueError('Please set --load_netG_checkpoint_path for evaluation.')
        self.netG.load_state_dict(torch.load(opt.load_netG_checkpoint_path, map_location=self.cuda))

        os.makedirs(opt.results_path, exist_ok=True)
        os.makedirs('%s/%s' % (opt.results_path, opt.name), exist_ok=True)

        opt_log = os.path.join(opt.results_path, opt.name, 'opt.txt')
        with open(opt_log, 'w') as outfile:
            outfile.write(json.dumps(vars(opt), indent=2))

    def _prepare_data(self, data):
        # Remove batch dimension if present.
        data = dict(data)
        for key in ['img', 'calib', 'smpl', 'smpl_face', 'smpl_normal', 'view_id', 'depth_samples', 'depth_surface', 'depth_maps']:
            if key in data:
                data[key] = _squeeze_batch(data[key])

        # smpl could be [V, 1, Nv, 3] from dataset; squeeze the extra dim.
        if 'smpl' in data and hasattr(data['smpl'], 'dim') and data['smpl'].dim() == 4:
            data['smpl'] = data['smpl'].squeeze(1)

        return data

    def eval(self, data, use_octree=True):
        with torch.no_grad():
            self.netG.eval()
            data = self._prepare_data(data)
            save_path = '%s/%s/result_%s.obj' % (self.opt.results_path, self.opt.name, data['name'])
            gen_mesh(self.opt, self.netG, self.cuda, data, save_path, use_octree=use_octree)


if __name__ == '__main__':
    if opt.test_folder_path is not None:
        opt.dataroot = opt.test_folder_path
        opt.dataroot_512 = opt.test_folder_path

    # Build dataset from processed multi-view data
    if os.path.exists(os.path.join(opt.dataroot, 'ProjParams.pkl')):
        dataset = TrainDataset_1129(opt, phase='test')
    else:
        dataset = TrainDataset(opt, phase='test')
    evaluator = Evaluator(opt, projection_mode=dataset.projection_mode)

    if len(dataset) == 0:
        raise RuntimeError('Empty dataset. Check --dataroot or --test_folder_path.')

    num_tests = max(1, opt.num_gen_mesh_test)
    num_tests = min(num_tests, len(dataset))

    # Evenly sample indices across the dataset
    for i in range(num_tests):
        idx = i * len(dataset) // num_tests
        data = dataset[idx]
        try:
            print('Processing:', data['name'])
            evaluator.eval(data, use_octree=True)
        except Exception as e:
            print('error:', e)
