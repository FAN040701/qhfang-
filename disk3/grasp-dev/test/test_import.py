# test_import.py
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# print(f"sys.path: {sys.path}")
import isaaclab.utils.math as math_utils
# from LPI.LPI import LPI
# try:
#     from test_std_env.shadow_hand_over_env import ShadowHandOverEnv
#     from test_std_env.shadow_hand_over_env_cfg import ShadowHandOverEnvCfg
#     # print("Import successful")
# except Exception as e:
#     print(f"Import error: {e}")

# import torch
# model = LPI()
# print("type of model:", type(model))
# lpi_path = "D:\\Internship\\2025_Spring\\Data\\dexgraspnet\\core-bottle-1a7ba1f4c892e2da30711cdbdbc73924\\lpi_local.pt"
# model = torch.load(lpi_path)[0]
# model.train()
import utils
print("utils module found at:", utils.__file__)
import utils.misc_utils