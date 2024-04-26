from dataclasses import dataclass


# # Local configuration for your machine
# @dataclass(frozen=True)
# class LocalConfig:
#     is_local_dev: bool = True

#     data_directory: str = "C:/Data/OCT/"

#     logging_enabled: bool = False

# Remote configuration for the cluster training
@dataclass(frozen=True)
class LocalConfig:
    is_local_dev: bool = False

    data_directory: str = "/gpfs/space/home/zaliznyi/data/"

    logging_enabled: bool = True
