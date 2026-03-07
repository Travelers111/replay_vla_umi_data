import trimesh as tm
import os

def stl_to_obj(stl_path, obj_path):
    mesh = tm.load_mesh(stl_path)
    mesh.export(obj_path)

if __name__ == "__main__":
    path = './meshes/ftumi_motor'
    for file in os.listdir(path):
        if file.endswith('.STL'):
            stl_file = os.path.join(path, file)
            obj_file = os.path.join(path, file.replace('.STL', '.obj'))
            stl_to_obj(stl_file, obj_file)
            print(f'Converted {stl_file} to {obj_file}')