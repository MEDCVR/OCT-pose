import open3d as o3d
import os
from numpy import radians as rad
import numpy as np

# Change this to the directory that you would like to transform
# The directory needs to contain STL files and a corresponding labels.csv file, and no other files
dir = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\CAD Data\\Test Samples 3'


# The following code loops through the directory and transforms the coordinate system for 
# each STL file
directory = os.fsencode(dir)
labels = np.genfromtxt(os.path.join(dir, 'labels.csv'), delimiter=',')
for file in os.listdir(directory):
    filename = os.fsdecode(file)
    if filename == 'labels.csv':
        continue
    filenum = filename.replace('.STL', '')
    filenum = filenum.replace('Sample', '')
    filenum = int(filenum)


    filepath = os.path.join(dir, filename)
    mesh = o3d.io.read_triangle_mesh(filepath)

    trans = labels[filenum, 1:4]
    rot = rad(labels[filenum, 6:])

    R = mesh.get_rotation_matrix_from_xyz(-rot)
    mesh = mesh.rotate(R, center=(0, 0, 0))
    mesh = mesh.translate(trans)
    mesh = o3d.geometry.TriangleMesh.compute_triangle_normals(mesh)
    o3d.io.write_triangle_mesh(filepath, mesh)