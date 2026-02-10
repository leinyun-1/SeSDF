from torch.utils.data import Dataset
import numpy as np
import os
import random
import math
import torchvision.transforms as transforms
from PIL import Image
import torch
import trimesh
import pickle
import cv2
import open3d as o3d

from ..geometry import perspective, index


class TrainDataset_1129(Dataset):
    @staticmethod
    def modify_commandline_options(parser, is_train):
        return parser

    def __init__(self, opt, phase='train'):
        self.opt = opt
        self.projection_mode = 'perspective'

        self.root = self.opt.dataroot
        self.is_train = (phase == 'train')
        self.load_size = self.opt.loadSize
        self.num_views = self.opt.num_views

        self.IMG = os.path.join(self.root, 'image')
        self.MASK = os.path.join(self.root, 'mask')
        self.DEPTH = os.path.join(self.root, 'smpl_depth')
        self.PARAM = os.path.join(self.root, 'ProjParams.pkl')

        dataset_root = os.path.dirname(self.root)
        self.SMPLX = os.path.join(dataset_root, 'smplx')
        self.OBJ = os.path.join(dataset_root, 'mesh')

        with open(self.PARAM, 'rb') as f:
            self.params = pickle.load(f)

        self.B_MIN = np.array([-1.0, -1.0, -1.0])
        self.B_MAX = np.array([1.0, 1.0, 1.0])

        self.num_sample_inout = self.opt.num_sample_inout
        self.num_sample_color = self.opt.num_sample_color

        self.view_list = self._build_view_list()
        self.subjects = self.get_subjects()

        self.to_tensor = transforms.Compose([
            transforms.Resize(self.load_size),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

        self.aug_trans = transforms.ColorJitter(brightness=opt.aug_bri, contrast=opt.aug_con, saturation=opt.aug_sat,
                                               hue=opt.aug_hue)

    def _build_view_list(self):
        vids = set()
        for key in self.params.keys():
            try:
                vid = int(key.split('_')[1])
                vids.add(vid)
            except Exception:
                continue
        return sorted(list(vids))

    def get_subjects(self):
        split_file = os.path.join(self.root, 'train1.txt' if self.is_train else 'test2.txt')
        with open(split_file, 'r') as f:
            subjects = [line.strip() for line in f if line.strip()]
        return sorted(subjects)

    def __len__(self):
        return len(self.subjects) * len(self.view_list)

    def _load_smpl(self, subject):
        smpl_path = os.path.join(self.SMPLX, subject, 'mesh_smplx.obj')
        smpl_obj = trimesh.load(smpl_path)
        smpl_vertex = torch.tensor(smpl_obj.vertices).float()
        smpl_face = torch.tensor(smpl_obj.faces)
        smpl_normal = torch.tensor(smpl_obj.vertex_normals)
        return smpl_vertex, smpl_face, smpl_normal

    def _load_mesh(self, subject):
        mesh_path = os.path.join(self.OBJ, subject, f'{subject}.obj')
        return trimesh.load(mesh_path)

    def _build_calib(self, K, R, t, orig_w, orig_h):
        # resize K to match load_size
        scale = float(self.load_size) / float(orig_w)
        K_adj = K.copy()
        K_adj[:2, :] *= scale
        K_adj[2, 2] = 1.0

        # thuman 自带的问题
        K_adj[1, :] *= -1.0
        K_adj[1, 2] += self.load_size

        # normalize pixel coords (0..W-1, 0..H-1) to [-1, 1] for grid_sample
        sx = 2.0 / float(self.load_size - 1)
        sy = 2.0 / float(self.load_size - 1)
        S = np.array([[sx, 0.0, -1.0],
                      [0.0, sy, -1.0],
                      [0.0, 0.0, 1.0]], dtype=np.float32)
        K_norm = S @ K_adj

        Rt = np.concatenate([R, t.reshape(3, 1)], axis=1)
        proj = K_norm @ Rt
        calib = np.eye(4, dtype=np.float32)
        calib[:3, :4] = proj
        return torch.from_numpy(calib).float()

    def _select_views(self, yid):
        view_ids = [self.view_list[(yid + len(self.view_list) // self.num_views * offset) % len(self.view_list)]
                    for offset in range(self.num_views)]
        if self.opt.random_multiview:
            view_ids = np.random.choice(self.view_list, self.num_views, replace=False)
        return view_ids

    def get_render_shape(self, subject, num_views, yid=0, random_sample=False):
        view_ids = self._select_views(yid)

        render_list = []
        calib_list = []
        view_id_list = []
        depth_sample_list = []
        depth_surface_list = []
        depth_map_list = []

        # canonical smpl
        smpl_vertex, smpl_face, smpl_normal = self._load_smpl(subject)

        # samples/surface generated first (need for depth sampling)
        sample_data = self.select_sampling_method(subject)

        for vid in view_ids:
            key = f'{subject}_{vid}'
            if key not in self.params:
                raise KeyError(f'Missing camera params: {key}')

            # choose image variant
            variant = 0
            # if self.is_train:
            #     variant = random.randint(0, 2)

            img_path = os.path.join(self.IMG, f'{subject}_{vid}_{variant}.png')
            mask_path = os.path.join(self.MASK, f'{subject}_{vid}_{variant}_mask.png')
            depth_path = os.path.join(self.DEPTH, f'{subject}_{vid}.png')

            image = Image.open(img_path).convert('RGB')
            mask = Image.open(mask_path).convert('L')

            orig_w, orig_h = image.size
            K = self.params[key]['K'][0]
            R = self.params[key]['R'][0]
            t = self.params[key]['t'][0]

            calib = self._build_calib(K, R, t, orig_w, orig_h)

            mask = transforms.Resize(self.load_size)(mask)
            mask = transforms.ToTensor()(mask).float()

            image = self.to_tensor(image)
            image = mask.expand_as(image) * image

            if self.is_train:
                image = self.aug_trans(image)

            render_list.append(image)
            calib_list.append(calib)
            view_id_list.append(torch.from_numpy(R).float())

            # depth map sampling (perspective projection)
            depth_map = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
            if depth_map is None:
                raise FileNotFoundError(depth_path)
            if depth_map.ndim == 3:
                depth_map = depth_map[:, :, 0]
            if depth_map.shape[0] != self.load_size or depth_map.shape[1] != self.load_size:
                depth_map = cv2.resize(depth_map, (self.load_size, self.load_size), interpolation=cv2.INTER_LINEAR)
            depth_map = depth_map.astype(np.float32) / 255.0
            depth_map = 1.0 / np.clip(depth_map, 1e-6, None)

            depth_map_t = torch.from_numpy(depth_map).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
            calib_t = calib.unsqueeze(0)

            def sample_depth(points_t):
                xyz = perspective(points_t, calib_t)
                uv = xyz[:, :2, :]
                depth = index(depth_map_t, uv)[0, 0]
                in_img = (uv[:, 0, :] >= -1.0) & (uv[:, 0, :] <= 1.0) & (uv[:, 1, :] >= -1.0) & (uv[:, 1, :] <= 1.0)
                depth[~in_img[0]] = 1e6
                return depth

            depth_sample_list.append(sample_depth(sample_data['samples'].unsqueeze(0)))
            depth_surface_list.append(sample_depth(sample_data['surface'].unsqueeze(0)))
            if not self.is_train:
                depth_map_list.append(depth_map_t.squeeze(0))

        result = {
            'img': torch.stack(render_list, dim=0),
            'calib': torch.stack(calib_list, dim=0),
            'smpl': smpl_vertex,
            'smpl_face': smpl_face,
            'smpl_normal': smpl_normal,
            'view_id': torch.stack(view_id_list, dim=0),
            'depth_samples': torch.stack(depth_sample_list, dim=0),
            'depth_surface': torch.stack(depth_surface_list, dim=0),
            **sample_data
        }
        if depth_map_list:
            result['depth_maps'] = torch.stack(depth_map_list, dim=0)
        return result

    def select_sampling_method(self, subject):
        if not self.is_train:
            random.seed(1991)
            np.random.seed(1991)
            torch.manual_seed(1991)

        mesh = self._load_mesh(subject)
        surface_points, surface_faces = trimesh.sample.sample_surface(mesh, self.num_sample_inout)
        surface_normals = mesh.face_normals[surface_faces]

        samples_pre, _ = trimesh.sample.sample_surface(mesh, 4 * self.num_sample_inout)
        sample_points = samples_pre + np.random.normal(scale=self.opt.sigma, size=samples_pre.shape)

        length = self.B_MAX - self.B_MIN
        random_points = np.random.rand(self.num_sample_inout // 4, 3) * length + self.B_MIN
        sample_points = np.concatenate([sample_points, random_points], 0)
        np.random.shuffle(sample_points)

        inside = mesh.contains(sample_points)
        inside_points = sample_points[inside]
        outside_points = sample_points[np.logical_not(inside)]

        nin = inside_points.shape[0]
        inside_points = inside_points[:self.num_sample_inout // 2] if nin > self.num_sample_inout // 2 else inside_points
        outside_points = outside_points[:self.num_sample_inout // 2] if nin > self.num_sample_inout // 2 else outside_points[:(self.num_sample_inout - nin)]

        sample_points = np.concatenate([inside_points, outside_points], 0).T
        surface_points = surface_points.T
        surface_normals = surface_normals.T

        sample_distance = self._get_unsigned_distance(mesh, sample_points.T)
        labels = np.concatenate([np.ones((1, inside_points.shape[0])), np.zeros((1, outside_points.shape[0]))], 1)
        sample_sdf = sample_distance * (labels.astype(np.float32) * 2 - 1) * (-1)

        samples_points = torch.Tensor(sample_points).float()
        surface_points = torch.Tensor(surface_points).float()
        surface_normals = torch.Tensor(surface_normals).float()
        labels = torch.Tensor(labels).float()
        sample_sdf = torch.Tensor(sample_sdf).float()

        return {
            'samples': samples_points,
            'surface': surface_points,
            'normals': surface_normals,
            'labels': labels,
            'sample_sdf': sample_sdf
        }

    def _get_unsigned_distance(self, mesh, query_point):
        mesh_o3d_legacy = o3d.geometry.TriangleMesh()
        mesh_o3d_legacy.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices))
        mesh_o3d_legacy.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.faces))
        mesh_o3d = o3d.t.geometry.TriangleMesh.from_legacy(mesh_o3d_legacy)
        query_point = o3d.core.Tensor(query_point, dtype=o3d.core.Dtype.Float32)
        scene = o3d.t.geometry.RaycastingScene()
        _ = scene.add_triangles(mesh_o3d)
        unsigned_distance = scene.compute_distance(query_point)
        return unsigned_distance.numpy()

    def get_item(self, index):
        sid = index % len(self.subjects)
        yid = (index // len(self.subjects)) % len(self.view_list)

        subject = self.subjects[sid]
        res = {
            'name': subject,
            'mesh_path': os.path.join(self.OBJ, subject, subject + '.obj'),
            'sid': sid,
            'yid': yid,
            'pid': 0,
            'b_min': self.B_MIN,
            'b_max': self.B_MAX,
        }

        render_data = self.get_render_shape(subject, num_views=self.num_views, yid=yid, random_sample=self.opt.random_multiview)
        res.update(render_data)
        return res

    def __getitem__(self, index):
        import cv2
        cv2.setNumThreads(0)
        return self.get_item(index)
