from models.dense_models.inception3d import Inception3D, InceptionConfig
from models.dense_models.resnext3d import ResNeXt3D, ResNeXtConfig
from models.dense_models.mednextv1.MedNeXtV1 import create_mednext_v1
from models.dense_models.v2v import V2VModel
import models.dense_models.resnet as dense_resnet
from models.mip.efficientnetB0 import SelectiveMultiViewPoseNet
from models.mip.standard_mip import Inception2D
from config import main_cfg as cfg
from config_utils import ModelType, TrainerType, ModelZoo
import lib.metrics as metr
import lib.data_transforms as trans
import lib.data_transforms_MIP as mip_trans

import torch
#import model_configs as net_cfg
from config import voxelnext_cfg, sparse_cfg, dense_cfg, mip_cfg, mednext_cfg, resnext_cfg, inception_cfg

from train_utils.trainer import Trainer
from train_utils.trainer_mip import TrainerMIP
from train_utils.trainer_voxelnext import Trainer as TrainerVoxelNeXt
import models.loss_funcs as lf
from models.loss_funcs import loss_keypoints, loss_pose_vector, GripperPoseLoss


__inception3d_cfg = {
    
    'model' : Inception3D,
    'model_type' : ModelType.Dense,
    'kwargs' : {'in_channels' : 1,
                'out_channels' : cfg.num_keypoints*3,
                'inception_config' : InceptionConfig},
    'metrics_func' : metr.calc_errors_from_regr_kps,
    'transform_func' : trans.transform_dense_regression,
    'criterion' : torch.nn.SmoothL1Loss(beta=0.05),
    'collate_func' : None,
    'trainer' : Trainer,
    'savename' : 'Inception3D'
}

__resnext_cfg = {
    
    'model' : ResNeXt3D,
    'model_type' : ModelType.Dense,
    'kwargs' : {'in_channels' : 1,
                'out_channels' : cfg.num_keypoints*3,
                'inception_config' : ResNeXtConfig},
    'metrics_func' : metr.calc_errors_from_regr_kps,
    'transform_func' : trans.transform_dense_regression,
    'criterion' : torch.nn.SmoothL1Loss(beta=0.05),
    'collate_func' : None,
    'trainer' : Trainer,
    'savename' : 'ResNeXt'
}


__mednext_cfg = {
    'model' : create_mednext_v1,
    'model_type' : ModelType.Dense,
    'kwargs' : {'in_channels' : 1, 
                'out_channels': cfg.num_keypoints,
                'model_id' : 'M', 
                'kernel_size' : 3,
                'deep_supervision': False
    },
    'metrics_func' : metr.calc_error_from_heatmap,
    'transform_func' : trans.transform_dense_heatmap,
    'criterion' : torch.nn.MSELoss(),
    'collate_func' : None,
    'trainer' : Trainer,
    'savename' : 'MedNeXt'
}


__v2v_cfg = {

    'model' : V2VModel,
    'model_type' : ModelType.Dense,
    'kwargs' : {'in_channels': 1, 
                'output_channels': cfg.num_keypoints, 
                'keypoints': True },
    'metrics_func' : metr.calc_error_from_heatmap,
    'transform_func' : trans.transform_dense_heatmap,
    'criterion' : torch.nn.MSELoss(),
    'collate_func' : None,
    'trainer' : Trainer,
    'savename' : 'V2V PoseNet'
}

__resnet_cfg = {
    'model' : getattr(dense_resnet, dense_cfg.resnet_type),
    'model_type' : ModelType.Dense,
    'kwargs' : {'in_channels': 1,
                'out_channels': cfg.num_keypoints*3},
    'metrics_func' : metr.calc_errors_from_regr_kps,
    'transform_func' : trans.transform_dense_regression,
    'criterion' : torch.nn.SmoothL1Loss(beta=0.05),
    'collate_func' : None,
    'trainer' : Trainer,
    'savename' : 'Dense ResNet'
}


__mip_cfg = {
    'model' : Inception2D,
    'model_type' : ModelType.MIP,
    'kwargs' : {'in_channels' : 2,
                'out_channels' : cfg.num_keypoints*3,
                'inception_config' : InceptionConfig},
    'metrics_func' : metr.calc_errors_from_regr_mip if cfg.mip_regression else metr.calc_errors_from_regr_kps,
    'transform_func' : mip_trans.transform_GessertMIP,
    'criterion' : torch.nn.MSELoss(),
    'collate_func' : None,
    'trainer' : TrainerMIP,
    'savename' : 'MIP'
}

_mip_loss_map = {
    0: loss_keypoints,
    1: GripperPoseLoss(),
    2: torch.nn.MSELoss(),
}

__multi_view_mip_cfg = {
    'model' : SelectiveMultiViewPoseNet,
    'model_type' : ModelType.MIP,
    'kwargs' : {'num_views' : cfg.num_views,
                'out_channels' : 8 if cfg.mip_regression else cfg.num_keypoints*3,
                'k_select' : cfg.k_select, # ADD this line with the desired value
                'backbone' : cfg.backbone,
                'dropout_rate' : cfg.dropout_rate,
                'use_soft_selection': False,
                'model_config' : mip_cfg},
    'metrics_func' : metr.calc_errors_from_regr_mip if cfg.mip_regression else metr.calc_errors_from_regr_kps,
    'transform_func' : mip_trans.transform_MultiViewMIP,
    'criterion': torch.nn.MSELoss(), # _mip_loss_map.get(cfg.mip_loss_fn, torch.nn.MSELoss()),
    'collate_func' : None,
    'trainer' : TrainerMIP,
    'savename' : 'MultiViewMIP'
}

__sparse_resnet_cfg = {}
__adapted_voxelnext_cfg = {}
# Add if statement so that MinkowskiEngine or spconv doesn't need to be installed for dense models
if cfg.model == ModelZoo.SparseResNet or cfg.model == ModelZoo.AdaptedVoxelNeXt:
    from models.sparse_models import sparse_resnet_spconv
    import lib.data_transforms_sparse as trans_sparse
    from lib.collate_funcs import mink_collate_fn, spconv_collate_fn
    from models.sparse_models.voxelnextOCT import VoxelNeXtOCT
    from train_utils.trainer_voxelnext import Trainer as TrainerVoxelNeXt
    
    
    __sparse_resnet_cfg = {
        'model' : getattr(sparse_resnet_spconv, sparse_cfg.resnet_type),
        'model_type' : ModelType.Sparse,
        'kwargs' : {'in_channels': 1,
                    'out_channels': cfg.num_keypoints*3},
        'metrics_func' : metr.calc_errors_from_regr_kps,
        'transform_func' : trans_sparse.transform_regression_spconv,
        'criterion' : torch.nn.SmoothL1Loss(beta=0.05),
        'collate_func' : spconv_collate_fn,
        'trainer' : Trainer,
        'savename' : 'Sparse ResNet'
    } 
    __adapted_voxelnext_cfg = {
        'model' : VoxelNeXtOCT,
        'model_type' : ModelType.Sparse,
        'kwargs' : {'input_channels' : 1, 
                    'num_keypoints' : cfg.num_keypoints, 
                    'model_config' : voxelnext_cfg,
                    'regress_rot' : cfg.regress_rot},
        'metrics_func' : metr.calc_errors_from_regr_kps,
        'transform_func' : trans_sparse.transform_voxelnext_spconv,
        'criterion' : lf.VoxelNeXtLoss(voxelnext_cfg.hm_loss, voxelnext_cfg.reg_loss, 
                                       (voxelnext_cfg.hm_weight, voxelnext_cfg.reg_weight)),
        'collate_func' : spconv_collate_fn,
        'trainer' : TrainerVoxelNeXt,
        'savename' : 'VoxelNeXtOCT'
    }

'''
    Inception3D = 0
    MedNeXt = 1
    ResNet = 2
    ResNeXt = 3
    V2VPoseNet = 4
    MIP = 5
    MultiViewMIP = 6
    SparseResNet = 7
    AdaptedVoxelNeXt = 8
'''
# Note: Must be in same numerical order as in Model Zoo (see comments above)!!
training_cfg_list = [__inception3d_cfg,
                    __mednext_cfg,
                    __resnet_cfg,
                    __resnext_cfg,
                    __v2v_cfg,
                    __mip_cfg,
                    __multi_view_mip_cfg,
                    __sparse_resnet_cfg,
                    __adapted_voxelnext_cfg
                    ]