import subprocess
import os
import argparse
import numpy as np

#parser = argparse.ArgumentParser()
#parser.add_argument('--start_i',type=int, required=True)
#a = parser.parse_args()


o10_split = ['002_master_chef_can', '003_cracker_box', '004_sugar_box', '005_tomato_soup_can', '006_mustard_bottle', '007_tuna_fish_can', '008_pudding_box', '009_gelatin_box', '010_potted_meat_can', '019_pitcher_base']


for root, dirs, files in os.walk('/apdcephfs/private_qihangfang/Codes/IBS-Grasping/Grasp_Dataset_v4/'):
    subprocesses = []
    dirs = o10_split
    for i, dir in enumerate(dirs):
        #if i < a.start_i:
        #    continue
        #if (os.path.exists(f'/apdcephfs/share_1330077/qihangfang/Data/ibs/{dir}/lpi_local.pt')):
        #    continue
        print(i, '/', len(dirs), ':', dir)

        cmd = f'CUDA_VISIBLE_DEVICES={i % 2} /opt/conda/envs/quick_test_env/bin/python /apdcephfs/private_qihangfang/Codes/LPI/LPI_ano.py --train --object_name={dir}'
        subprocess_reloc = subprocess.Popen(cmd, shell=True)
        subprocesses.append(subprocess_reloc)
        if i == (len(dirs) - 1) or len(subprocesses) == 10:
            for j in range(len(subprocesses)):
                subprocesses[j].communicate()
            break

    break
