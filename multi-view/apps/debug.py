import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
ROOT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import trimesh

from torch.utils.data import Dataset

from lib.options import BaseOptions
from lib.model import HGPIFuNet
from lib.train_util import reshape_multiview_tensors, reshape_sample_tensor
from lib.data.TrainDataset_1129 import TrainDataset_1129


class FakeMultiViewDataset(Dataset):
    def __init__(self, opt, num_views=3, num_points=1024, num_surface=1024, image_size=64):
        self.opt = opt
        self.num_views = num_views
        self.num_points = num_points
        self.num_surface = num_surface
        self.image_size = image_size

        mesh = trimesh.creation.icosphere(subdivisions=1, radius=0.5)
        self.smpl_vertex = torch.from_numpy(mesh.vertices).float()  # [Nv, 3]
        self.smpl_face = torch.from_numpy(mesh.faces).long()        # [Nf, 3]
        self.smpl_normal = torch.from_numpy(mesh.vertex_normals).float()  # [Nv, 3]

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        v = self.num_views
        h = self.image_size
        w = self.image_size
        n = self.num_points
        ns = self.num_surface

        img = torch.randn(v, 3, h, w)
        calib = torch.eye(4).unsqueeze(0).repeat(v, 1, 1)

        samples = torch.randn(3, n) * 0.5
        surface = torch.randn(3, ns) * 0.5
        normals = torch.randn(3, ns)
        normals = normals / (normals.norm(dim=0, keepdim=True).clamp_min(1e-6))

        labels = torch.randint(0, 2, (1, n)).float()
        sample_sdf = torch.randn(1, n) * 0.1

        depth_samples = torch.rand(v, n) + 0.1
        depth_surface = torch.rand(v, ns) + 0.1

        angles = torch.linspace(0, 2 * np.pi, v + 1)[:-1]
        view_id = []
        for a in angles:
            ca = torch.cos(a)
            sa = torch.sin(a)
            view_id.append(torch.tensor([[ca, 0.0, sa],
                                         [0.0, 1.0, 0.0],
                                         [-sa, 0.0, ca]]))
        view_id = torch.stack(view_id, dim=0)

        return {
            'name': f'debug_{idx}',
            'img': img,
            'calib': calib,
            'samples': samples,
            'surface': surface,
            'labels': labels,
            'normals': normals,
            'sample_sdf': sample_sdf,
            'smpl': self.smpl_vertex,
            'smpl_face': self.smpl_face,
            'smpl_normal': self.smpl_normal,
            'depth_samples': depth_samples,
            'depth_surface': depth_surface,
            'view_id': view_id,
            'b_min': np.array([-0.5, -0.5, -0.5]),
            'b_max': np.array([0.5, 0.5, 0.5])
        }


def main():
    torch.manual_seed(0)

    opt = BaseOptions().parse()
    opt.num_views = 8
    opt.loadSize = 64

    dataset = FakeMultiViewDataset(opt, num_views=opt.num_views, num_points=1024, num_surface=1024, image_size=opt.loadSize)
    data = dataset[0]

    device = torch.device('cuda:%d' % opt.gpu_id) if torch.cuda.is_available() else torch.device('cpu')
    net = HGPIFuNet(opt, projection_mode='orthogonal').to(device=device)

    # Mimic training pipeline
    image_tensor = data['img'].unsqueeze(0).to(device=device)          # [B, V, 3, H, W]
    calib_tensor = data['calib'].unsqueeze(0).to(device=device)        # [B, V, 4, 4]
    sample_tensor = data['samples'].unsqueeze(0).to(device=device)     # [B, 3, N]
    surface_tensor = data['surface'].unsqueeze(0).to(device=device)    # [B, 3, Ns]

    smpl_tensor = data['smpl'].unsqueeze(0).to(device=device)          # [B, Nv, 3]
    smpl_face_tensor = data['smpl_face'].unsqueeze(0).to(device=device) # [B, Nf, 3]
    smpl_normal_tensor = data['smpl_normal'].unsqueeze(0).to(device=device) # [B, Nv, 3]

    depth_sample_tensor = data['depth_samples'].unsqueeze(0).to(device=device)  # [B, V, N]
    depth_surface_tensor = data['depth_surface'].unsqueeze(0).to(device=device) # [B, V, Ns]
    view_id_tensor = data['view_id'].unsqueeze(0).to(device=device)             # [B, V, 3, 3]

    label_tensor = data['labels'].unsqueeze(0).to(device=device)        # [B, 1, N]
    normal_tensor = data['normals'].unsqueeze(0).to(device=device)      # [B, 3, Ns]
    sdf_tensor = data['sample_sdf'].unsqueeze(0).to(device=device)      # [B, 1, N]

    image_tensor, calib_tensor = reshape_multiview_tensors(image_tensor, calib_tensor)
    if opt.num_views > 1:
        sample_tensor = reshape_sample_tensor(sample_tensor, opt.num_views)
        surface_tensor = reshape_sample_tensor(surface_tensor, opt.num_views)

    net.eval()
    with torch.no_grad():
        res, error = net.forward(
            image_tensor,
            sample_tensor,
            surface_tensor,
            calib_tensor,
            smpl_vertex=smpl_tensor,
            smpl_face=smpl_face_tensor,
            smpl_normal=smpl_normal_tensor,
            depth_sample=depth_sample_tensor,
            depth_surface=depth_surface_tensor,
            labels=label_tensor,
            normals=normal_tensor,
            sdf=sdf_tensor,
            view_id=view_id_tensor,
        )

    print('forward ok')
    print('pred shape:', tuple(res.shape))
    print('loss:', float(error.item()))


def test_traindataset1129():
    opt = BaseOptions().parse()
    opt.dataroot = '/home/leinyun/dataset/Thuman2.1_render_1129'
    opt.loadSize = 256
    opt.num_views = 8

    dataset = TrainDataset_1129(opt, phase='train')
    data = dataset[0]

    print('TrainDataset_1129 sample keys:', sorted(list(data.keys())))
    print('img:', tuple(data['img'].shape))
    print('calib:', tuple(data['calib'].shape))
    print('smpl:', tuple(data['smpl'].shape))
    print('smpl_face:', tuple(data['smpl_face'].shape))
    print('smpl_normal:', tuple(data['smpl_normal'].shape))
    print('samples:', tuple(data['samples'].shape))
    print('surface:', tuple(data['surface'].shape))
    print('depth_samples:', tuple(data['depth_samples'].shape))
    print('depth_surface:', tuple(data['depth_surface'].shape))
    print('view_id:', tuple(data['view_id'].shape))


def test_traindataset1129_net():
    opt = BaseOptions().parse()
    opt.dataroot = '/home/leinyun/dataset/Thuman2.1_render_1129'
    opt.loadSize = 256
    opt.num_views = 8
    opt.sigma = 0.05

    dataset = TrainDataset_1129(opt, phase='train')
    data = dataset[0]

    device = torch.device('cuda:%d' % opt.gpu_id) if torch.cuda.is_available() else torch.device('cpu')
    net = HGPIFuNet(opt, projection_mode='perspective').to(device=device)

    image_tensor = data['img'].unsqueeze(0).to(device=device)
    calib_tensor = data['calib'].unsqueeze(0).to(device=device)
    sample_tensor = data['samples'].unsqueeze(0).to(device=device)
    print('sample max and min', sample_tensor.max().item(), sample_tensor.min().item())
    surface_tensor = data['surface'].unsqueeze(0).to(device=device)

    smpl_tensor = data['smpl'].unsqueeze(0).to(device=device)
    smpl_face_tensor = data['smpl_face'].unsqueeze(0).to(device=device)
    smpl_normal_tensor = data['smpl_normal'].unsqueeze(0).to(device=device)

    depth_sample_tensor = data['depth_samples'].unsqueeze(0).to(device=device)
    depth_surface_tensor = data['depth_surface'].unsqueeze(0).to(device=device)
    view_id_tensor = data['view_id'].unsqueeze(0).to(device=device)

    label_tensor = data['labels'].unsqueeze(0).to(device=device)
    normal_tensor = data['normals'].unsqueeze(0).to(device=device)
    sdf_tensor = data['sample_sdf'].unsqueeze(0).to(device=device)

    image_tensor, calib_tensor = reshape_multiview_tensors(image_tensor, calib_tensor)
    if opt.num_views > 1:
        sample_tensor = reshape_sample_tensor(sample_tensor, opt.num_views)
        surface_tensor = reshape_sample_tensor(surface_tensor, opt.num_views)

    net.train()
    res, error = net.forward(
        image_tensor,
        sample_tensor,
        surface_tensor,
        calib_tensor,
        smpl_vertex=smpl_tensor,
        smpl_face=smpl_face_tensor,
        smpl_normal=smpl_normal_tensor,
        depth_sample=depth_sample_tensor,
        depth_surface=depth_surface_tensor,
        labels=label_tensor,
        normals=normal_tensor,
        sdf=sdf_tensor,
        view_id=view_id_tensor,
    )
    print('TrainDataset_1129 + net forward ok')
    print('pred shape:', tuple(res.shape))
    print('loss:', float(error.item()))


def make_train_test_split():
    '''
    在 /home/leinyun/dataset/Thuman2.1_render_1129/ 下创建 train1.txt 和 test2.txt
    其中train1.txt 包含前421个模型名称（0000，0001，，，0420），test2.txt 包含第422个到第526个（0421，0422，，，0525）
    每个sub一行
    '''
    root = '/home/leinyun/dataset/Thuman2.1_render_1129'
    train_path = os.path.join(root, 'train1.txt')
    test_path = os.path.join(root, 'test2.txt')

    train_ids = [f'{i:04d}' for i in range(0, 421)]
    test_ids = [f'{i:04d}' for i in range(421, 526)]

    with open(train_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(train_ids) + '\n')
    with open(test_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(test_ids) + '\n')

    print('Wrote', train_path, 'and', test_path)

def test_cuda():
    print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    print(torch.cuda.get_device_name(1), torch.cuda.get_device_capability(1))


if __name__ == '__main__':
    #main()
    #test_traindataset1129()
    #test_traindataset1129_net()
    #make_train_test_split()
    test_cuda()
