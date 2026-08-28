# import socket
# import os


from cortexchange.wdclient import init_downloader
import os
import warnings
from dotenv import load_dotenv
load_dotenv()


# Suppress specific xFormers-related warnings
warnings.filterwarnings(
    "ignore",
    message="xFormers is available*",
    category=UserWarning,
)

# Make sure to store these variables.
login = os.getenv("WD_LOGIN")
password = os.getenv("WD_PASSWORD")
init_downloader(
    url="https://researchdrive.surf.nl/public.php/webdav/",
    cache=f"{os.path.join(os.path.expanduser('~'), '.cache/cortexchange')}",
    login=login,
    password=password,
)
from cortexchange.architecture import get_architecture, Architecture

TransferLearning: type(Architecture) = get_architecture("surf/TransferLearningV2")
model = TransferLearning(
    device="cpu", model_name="surf/dino_big_lora_tune_posclsreg_may_O2_aug_099"
)

print(model.model.kwargs)
print(model.config)

# convert config dict to yaml and save it to a file
import yaml

with open("config.yaml", "w") as f:
    yaml.dump(model.config, f)


# torch_tensor = model.prepare_data(
#     "ILTJ160454.72+555949.7_selfcal/selfcal_007-MFS-image.fits"
# )
# for i in range(56, 2044, 56):
#     torch_tensor = model.prepare_data(
#         "/scratch-shared/CORTEX/public.spider.surfsara.nl/lofarvwf/jdejong/CORTEX/calibrator_selection_robertjan/cnn_data/stop/ILTJ142906.77+334820.3_image_009-MFS-image.fits",
#         resize=i,
#     )
#     print(torch_tensor.shape)
#     pred, _ = model.predict(torch_tensor)
#     print(pred.item())