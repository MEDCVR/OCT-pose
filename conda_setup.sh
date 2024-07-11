# conda activate <env>
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
conda install matplotlib
conda install -c conda-forge wandb
conda install -c conda-forge tqdm
conda install -c conda-forge ninja
conda install scipy
conda install -c plotly plotly=5.19.0
pip install stl-to-voxel