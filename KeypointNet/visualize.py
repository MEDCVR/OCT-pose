import open3d as o3d
import json
import numpy as np
import seaborn as sns
import os
#import makepath
from utils.vis_util import visualize_volume
from kputils import get_np_voxel_and_keypoints, naive_read_pcd



def convert_to_voxel_and_visualize(pcd):
    # Create a voxel grid from the point cloud with a voxel_size of 0.01
    voxel_grid=o3d.geometry.VoxelGrid.create_from_point_cloud(pcd, voxel_size=0.01)

    # Initialize a visualizer object
    vis = o3d.visualization.Visualizer()
    # Create a window, name it and scale it
    vis.create_window(window_name='Bunny Visualize', width=800, height=600)

    # Add the voxel grid to the visualizer
    vis.add_geometry(voxel_grid)

    # We run the visualizater
    vis.run()
    # Once the visualizer is closed destroy the window and clean up
    vis.destroy_window()


if __name__ == "__main__":
    class_id = '03001627'
    model_id = '9e3dba0e6fd3408bf382e154aede1b6a'
    
    path = 'C:\\Users\\Micro Lab ML\\Desktop\\Erik\\OCT Project\\pose\\KeypointNet\\KeypointNet'
    labels = json.load(open(os.path.join(path,'annotations/chair.json')))
    label = [label for label in labels if label['model_id'] == model_id][0]
    
    pc, colors = naive_read_pcd(os.path.join(path, 'pcds/{}/{}.pcd'.format(class_id, model_id)))
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pc)
    pcd.colors = o3d.utility.Vector3dVector(colors / 255.)
    
    # Convert to voxel and visualize
    voxnp, keypoints = get_np_voxel_and_keypoints(pcd, label)
    keypoints = np.array(keypoints)
    visualize_volume(voxnp, keypoints)
    
    palette = sns.color_palette("bright", 25)  # create color palette
    
    # draw pcd and keypoints
    mesh_spheres = []
    for kp in label['keypoints']:
        mesh_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.02)
        mesh_sphere.translate(pc[kp['pcd_info']['point_index']])
        mesh_sphere.paint_uniform_color(palette[kp['semantic_id']])
        mesh_spheres.append(mesh_sphere)
    
    print('visualizing point cloud with keypoints highlighted')
    o3d.visualization.draw_geometries([pcd, *mesh_spheres])
    
    # draw mesh and keypoints
    textured_mesh = o3d.io.read_triangle_mesh('models/{}/{}/models/model_normalized.obj'.format(class_id, model_id))
    textured_mesh.compute_vertex_normals()
    vertices = np.array(textured_mesh.vertices)
    faces = np.array(textured_mesh.triangles)
    
    mesh_spheres = []
    for kp in label['keypoints']:
        mesh_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.02)
        face_coords = vertices[faces[kp['mesh_info']['face_index']]]
        mesh_sphere.translate(face_coords.T @ kp['mesh_info']['face_uv'])
        mesh_sphere.paint_uniform_color(palette[kp['semantic_id']])
        mesh_spheres.append(mesh_sphere)
        
    print('visualizing mesh with keypoints highlighted')
    o3d.visualization.draw_geometries([textured_mesh, *mesh_spheres])
    
    # draw ply and keypoints
    textured_mesh = o3d.io.read_triangle_mesh('models/{}/{}/models/model_normalized.ply'.format(class_id, model_id))
    textured_mesh.compute_vertex_normals()
    vertices = np.array(textured_mesh.vertices)
    faces = np.array(textured_mesh.triangles)
    
    mesh_spheres = []
    for kp in label['keypoints']:
        mesh_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.02)
        face_coords = vertices[faces[kp['mesh_info']['face_index']]]
        mesh_sphere.translate(face_coords.T @ kp['mesh_info']['face_uv'])
        mesh_sphere.paint_uniform_color(palette[kp['semantic_id']])
        mesh_spheres.append(mesh_sphere)
        
    print('visualizing ply mesh with keypoints highlighted')
    o3d.visualization.draw_geometries([textured_mesh, *mesh_spheres])