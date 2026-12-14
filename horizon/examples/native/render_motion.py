"""Headless video rendering of Kyon motions in a reaching scene (Open3D + EGL).

  renderer = SceneRenderer(case)
  frames = [renderer.frame(q, "label") for q in configurations]
  write_video(frames, "motion.mp4", fps=30)

The robot comes from the same prepared URDF as the Viser viewer (meshes, or
collision spheres where meshes are missing; the floating base is placed with
its native frame pose). The scene shows the obstacles (red), the ground, the
target (orange sphere, with an axis triad for a 6D target) and optionally a
tool path (blue). Needs no display: Open3D's offscreen renderer uses EGL.
"""
import tempfile

import numpy as np

from horizon.examples.native.reaching_scene import TOOL, URDF, obstacle_meshes

CAMERA = dict(eye=(2.3, -1.9, 1.7), center=(.45, 0., .65), up=(0., 0., 1.), fov=45.)


def _material(color, alpha=1., shader=None):
    from open3d.visualization import rendering
    material = rendering.MaterialRecord()
    material.base_color = (*[c/255 for c in color], alpha)
    material.shader = shader or ("defaultLitTransparency" if alpha < 1 else "defaultLit")
    return material


def _o3d_mesh(mesh):
    import open3d as o3d
    result = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.array(mesh.vertices, float)),  # writable copies
                                       o3d.utility.Vector3iVector(np.array(mesh.faces, np.int32)))
    result.compute_vertex_normals()
    return result


def _quaternion_matrix(xyzw):
    x, y, z, w = np.asarray(xyzw, float)/np.linalg.norm(xyzw)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


class SceneRenderer:
    def __init__(self, case, robot=None, width=640, height=480, target=None, camera=CAMERA):
        """target: 3 (position) or 7 (pose: position, quaternion x y z w) entries;
        default the case's position target."""
        import open3d as o3d
        import yourdfpy
        from open3d.visualization import rendering
        from horizon.examples.native.visualization import _viewer_urdf
        from horizon.robot import NativeRobot

        self.robot = robot or NativeRobot(URDF)
        self._directory = tempfile.TemporaryDirectory(prefix="horizon-render-")
        prepared, self.base_frame = _viewer_urdf(URDF, self._directory.name)
        self.urdf = yourdfpy.URDF.load(prepared, load_meshes=True, build_scene_graph=True)
        self.joints = [(name, self.robot.raw.joint_iq(name)) for name in self.urdf.actuated_joint_names]
        self.renderer = rendering.OffscreenRenderer(width, height)
        scene = self.scene = self.renderer.scene
        scene.set_background((1., 1., 1., 1.))
        scene.scene.set_sun_light((-.4, .3, -1.), (1., 1., 1.), 90000)
        scene.scene.enable_sun_light(True)

        graph = self.urdf.scene
        self.nodes = list(graph.graph.nodes_geometry)
        robot_material = _material((150, 156, 165))
        for node in self.nodes:
            _, geometry = graph.graph.get(node)
            scene.add_geometry(f"robot/{node}", _o3d_mesh(graph.geometry[geometry]), robot_material)

        ground = o3d.geometry.TriangleMesh.create_box(4., 4., .01)
        ground.translate((-1.5, -2., -.01))
        ground.compute_vertex_normals()
        scene.add_geometry("ground", ground, _material((225, 225, 225)))
        for i, mesh in enumerate(obstacle_meshes(case)):
            scene.add_geometry(f"obstacle/{i}", _o3d_mesh(mesh), _material((205, 70, 70), .55))

        target = np.asarray(case.target if target is None else target, float)
        marker = o3d.geometry.TriangleMesh.create_sphere(.025)
        marker.translate(target[:3])
        marker.compute_vertex_normals()
        scene.add_geometry("target", marker, _material((240, 114, 48)))
        if target.size == 7:
            axes = o3d.geometry.TriangleMesh.create_coordinate_frame(.12)
            transform = np.eye(4)
            transform[:3, :3], transform[:3, 3] = _quaternion_matrix(target[3:]), target[:3]
            axes.transform(transform)
            scene.add_geometry("target_axes", axes, _material((255, 255, 255), shader="defaultUnlit"))
        camera = camera or CAMERA
        self.renderer.setup_camera(camera["fov"], camera["center"], camera["eye"], camera["up"])

    def set_path(self, points, color=(37, 125, 224)):
        """A polyline (e.g. the tool path), replacing the previous one."""
        import open3d as o3d
        if self.scene.has_geometry("path"):
            self.scene.remove_geometry("path")
        points = np.asarray(points, float).reshape(-1, 3)
        if len(points) < 2:
            return
        lines = o3d.geometry.LineSet(o3d.utility.Vector3dVector(points),
                                     o3d.utility.Vector2iVector([[i, i+1] for i in range(len(points)-1)]))
        material = _material(color, shader="unlitLine")
        material.line_width = 3.
        self.scene.add_geometry("path", lines, material)

    def tool(self, q):
        return np.asarray(self.robot.framePositions([TOOL], q)).ravel()

    def frame(self, q, label=None):
        """The image (height x width x 3, uint8) of configuration q."""
        q = np.asarray(q, float).ravel()
        self.urdf.update_cfg({name: q[iq] for name, iq in self.joints})
        base = np.eye(4)
        if self.base_frame is not None:
            pose = np.asarray(self.robot.framePose(self.base_frame, q)).ravel()
            base[:3, :3], base[:3, 3] = _quaternion_matrix(pose[3:]), pose[:3]
        graph = self.urdf.scene.graph
        for node in self.nodes:
            self.scene.set_geometry_transform(f"robot/{node}", base @ graph.get(node)[0])
        image = np.array(self.renderer.render_to_image())
        if label:
            import cv2
            for i, line in enumerate(label.split("\n")):
                cv2.putText(image, line, (12, 28 + 24*i), cv2.FONT_HERSHEY_SIMPLEX, .6, (11, 11, 11), 1,
                            cv2.LINE_AA)
        return image


def write_video(frames, path, fps=30):
    """H.264 mp4 (yuv420p, plays in browsers)."""
    import imageio.v2 as imageio
    with imageio.get_writer(str(path), fps=fps, codec="libx264", pixelformat="yuv420p",
                            ffmpeg_params=["-crf", "26", "-movflags", "+faststart"], macro_block_size=8) as writer:
        for frame in frames:
            writer.append_data(frame)
