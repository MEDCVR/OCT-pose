import numpy as np
import os
import json
from util import load_npy

def volume2pcloud(volume : np.ndarray, intensity_threshold : float):
    ''' Converts OCT voxel volume to point cloud format. Every 
        voxel that is above the set intensity threshold is added to a
        numpy array containing point clouds and their intensity. 

        *Returns*: nx4 ndarray [[x1, y1, z1, intensity1],
                                ....
                                [xn, yn, zn, intensityn]]
    '''
    #pcloud_range = np.array([16, 16, 40])

    sx, sy, sz = volume.shape
    i_max = volume.max()
    out = []
    for i in range(sx):
        for j in range(sy):
            for k in range(sz):
                # Load and Normalize intensity from 0 to 1
                intensity = volume[i, j, k]/i_max
                if intensity > intensity_threshold:
                    out.append(np.array([i, j, k, intensity]))

    return np.array(out)



def convert_label(oct_json : dict, savepath : str):
    '''Converts our label format to OpenPCDet label format'''
    f = open(savepath, 'w+')
    #f.write("# format: [x y z dx dy dz heading_angle category_name]\n")
    bbox = oct_json["bbox0"]
    f.write(str(bbox["x"]) + ' ' + str(bbox["y"]) + ' ' + str(bbox["z"]) + ' ' + str(bbox["w"]) + ' ' + str(bbox["h"]) + ' ' + str(bbox["d"]) + ' ' + str(bbox["ry"]) + ' box0' + '\n')
    bbox = oct_json["bbox1"]
    f.write(str(bbox["x"]) + ' ' + str(bbox["y"]) + ' ' + str(bbox["z"]) + ' ' + str(bbox["w"]) + ' ' + str(bbox["h"]) + ' ' + str(bbox["d"]) + ' ' + str(bbox["ry"]) + ' box1' + '\n')
    bbox = oct_json["bbox2"]
    f.write(str(bbox["x"]) + ' ' + str(bbox["y"]) + ' ' + str(bbox["z"]) + ' ' + str(bbox["w"]) + ' ' + str(bbox["h"]) + ' ' + str(bbox["d"]) + ' ' + str(bbox["ry"]) + ' box2' + '\n')

    f.close()



if __name__ == '__main__':

    # Intensity threshold (normalized)
    threshold = 0.7

    root_dir = '/home/microlab/Erik/OpenPCDet/data/custom'

    dir_dict = {
        "vol orig" : "ISMR Volumes Downsample x7",
        "pcloud target" : "points",
        "label orig" : "bot1",
        "label target" : "labels"
    }

    trainfile = open(os.path.join(root_dir, 'ImageSets', 'train.txt'), 'w+')
    valfile = open(os.path.join(root_dir, 'ImageSets', 'val.txt'), 'w+')

    for dir in os.listdir(os.path.join(root_dir, dir_dict["vol orig"])):
        print('Current dir:', dir)
        vol_dir = os.path.join(root_dir, dir_dict["vol orig"], dir)
        directory = os.fsencode(vol_dir)
        
        dir_name = dir.replace('_downsample', '')

        for file in os.listdir(directory):
            filename_vol = os.fsdecode(file)
            filename = filename_vol.replace('.npy', '')
            prefix = dir_name + '_'

            
            print("Processing", filename)
            vol = load_npy(os.path.join(vol_dir, filename_vol))

            filename_vol = prefix+filename_vol
            pcloud = volume2pcloud(vol, intensity_threshold=threshold) 
            np.save(os.path.join(root_dir, dir_dict["pcloud target"], filename_vol), pcloud)

            f = open(os.path.join(root_dir,'labels all', dir_name, filename + '.json'))
            labels = json.load(f)
            filename_full = prefix+filename
            convert_label(labels, os.path.join(root_dir, dir_dict["label target"], filename_full + '.txt'))
            # Add to image set files
            filenum = filename.replace('set', '')
            num = int(filenum[0])
            
            if num > 7:
                valfile.write('{}\n'.format(filename_full))
            else:
                trainfile.write('{}\n'.format(filename_full))