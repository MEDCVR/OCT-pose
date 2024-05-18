import numpy as np


@dataclass(frozen=True)
class BaseConfig:
    tar_range = np.array([0, 1, 2])

    data_root: str = os.path.join(LocalConfig.data_directory, "ISMR OCT Data - Downsampled")

    downsample_factor: int = 2 if is_data_real else 2
    slices28: bool = True  # Real-time OCT scanner will produce 28x1152x1936 volumes

    model_type: str = 'inception'  # 'inception', 'resnext'

    epochs_num: int = 500
    batch_size: int = 25
    lr: float = 1e-5
    val_split: float = 0.2
    weight_decay: float = 0  # 1e-3

    loader_num_workers: int = 12 if platform.system() != 'Windows' else 0

    date_time: str = datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    commit_hash: str = git.Repo(search_parent_directories=True).head.object.hexsha

    device: torch.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    dtype: torch.dtype = torch.float

    def __post_init__(self):
        if self.device == torch.device('cuda'):
            torch.backends.cudnn.enabled = True
            cudnn.benchmark = True
        print('cudnn.enabled: ', torch.backends.cudnn.enabled)
        print('cudnn.benchmark: ', cudnn.benchmark)
