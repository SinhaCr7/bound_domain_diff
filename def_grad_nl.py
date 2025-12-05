import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

def generate_points(n_points, lower_bounds, upper_bounds):

    lower, upper = np.array(lower_bounds, dtype=np.float32), np.array(upper_bounds, dtype=np.float32)

    if lower.shape != upper.shape:
        raise ValueError("lower_bounds and upper_bounds must have same shape.")
    if np.any(upper <= lower):
        raise ValueError("Each upper bound must be > corresponding lower bound.")

    dim = len(lower)
    if dim not in (2, 3):
        raise ValueError("Unsupported domain. Choose either of 2D or 3D domains.")

    pts = lower + (upper - lower) * np.random.rand(n_points, dim)

    if dim == 2:
        fig, ax = plt.subplots()
        ax.scatter(pts[:, 0], pts[:, 1], s=15, color="blue", alpha = 0.1)
        ax.set_xlim(lower[0], upper[0])
        ax.set_ylim(lower[1], upper[1])
        ax.set_aspect("equal", "box")

    elif dim == 3:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=15, color="blue", alpha = 0.1)
        ax.set_xlim(lower[0], upper[0])
        ax.set_ylim(lower[1], upper[1])
        ax.set_zlim(lower[2], upper[2])

    return pts, fig, ax

def find_neighbors(pts, query_point, fig, ax, k=None, radius=None, shape=None, params=None, bounding_radius=None):

    tree = cKDTree(pts)
    q = np.asarray(query_point, dtype=float)
    dim = pts.shape[1]
    
    if not dim in [2, 3]:
        raise ValueError("Unsupported domain. Choose either of 2D or 3D domains.")
    
    else:

        if shape is None:

            if k is not None and radius is not None:
                raise ValueError("Pick either k-nearest OR radius search.")

            if k is not None:
                distances, indices = tree.query(q, k=k)
                indices = np.atleast_1d(indices)

            elif radius is not None:
                indices = tree.query_ball_point(q, r=radius)
                distances = np.linalg.norm(pts[indices] - q, axis=1)
                indices = np.array(indices)

            else:
                raise ValueError("Specify k (number of nearest neighbours) or radius.")

        else:

            if params is None:
                params = {}

            if dim == 2:
                theta = params.get("theta", 0.0)
                R = np.array([[ np.cos(theta),  np.sin(theta)],
                            [-np.sin(theta),  np.cos(theta)]])
            else:
                
                if dim == 3:

                    # User-provided rotation matrix: R
                    if "R" in params:
                        R = np.asarray(params["R"], dtype=float)

                    # Generate rotation matrix from Euler angles
                    elif "roll" in params or "pitch" in params or "yaw" in params:

                        roll  = params.get("roll",  0.0)   # rotation about X
                        pitch = params.get("pitch", 0.0)   # rotation about Y
                        yaw   = params.get("yaw",   0.0)   # rotation about Z

                        cy, sy = np.cos(yaw),   np.sin(yaw)
                        cp, sp = np.cos(pitch), np.sin(pitch)
                        cr, sr = np.cos(roll),  np.sin(roll)

                        Rx = np.array([[ 1,  0,   0],
                                    [ 0, cr, -sr],
                                    [ 0, sr,  cr]])

                        Ry = np.array([[ cp,  0, sp],
                                    [  0,  1,  0],
                                    [-sp,  0, cp]])
                        
                        Rz = np.array([[ cy, -sy,  0],
                                    [ sy,  cy,  0],
                                    [  0,   0,  1]])                        

                        R = Rx @ Ry @ Rz    # XYZ rotation (roll–pitch–yaw)

                    else:
                        R = np.eye(3)                

            def local(pt):
                return R @ (pt - q)

            # ---------------------------------
            # ----------- 2D SHAPES -----------
            # ---------------------------------

            def circle_2d(pt):
                r = params["radius"]
                return np.linalg.norm(pt - q) <= r

            def ellipse_2d(pt):
                a, b = params["a"], params["b"]
                x, y = pt - q
                return (x*x)/(a*a) + (y*y)/(b*b) <= 1

            def rectangle_2d(pt):
                hw, hh = params["half_width"], params["half_height"]
                x, y = pt - q
                return abs(x) <= hw and abs(y) <= hh

            def oriented_rectangle_2d(pt):
                hw, hh = params["half_width"], params["half_height"]
                x, y = local(pt)
                return abs(x) <= hw and abs(y) <= hh

            def rotated_ellipse_2d(pt):
                a, b = params["a"], params["b"]
                x, y = local(pt)
                return (x*x)/(a*a) + (y*y)/(b*b) <= 1

            # -------------------------------
            # ---------- 3D SHAPES ----------
            # -------------------------------

            def sphere_3d(pt):
                r = params["radius"]
                return np.linalg.norm(pt - q) <= r

            def ellipsoid_3d(pt):
                a, b, c = params["a"], params["b"], params["c"]
                x, y, z = local(pt)
                return (x*x)/(a*a) + (y*y)/(b*b) + (z*z)/(c*c) <= 1

            def cube_3d(pt):
                L = params["half_length"]
                x, y, z = local(pt)
                return abs(x) <= L and abs(y) <= L and abs(z) <= L

            def cuboid_3d(pt):
                hx, hy, hz = params["hx"], params["hy"], params["hz"]
                x, y, z = local(pt)
                return abs(x) <= hx and abs(y) <= hy and abs(z) <= hz

            def cylinder_3d(pt):
                r, h = params["radius"], params["height"]
                x, y, z = local(pt)
                return (x*x + y*y <= r*r) and (abs(z) <= h/2)

            # ---------------------------
            # Shape Maps
            # ---------------------------

            shape_map_2d = {"circle": circle_2d, 
                            "ellipse": ellipse_2d, 
                            "rectangle": rectangle_2d, 
                            "oriented_rectangle": oriented_rectangle_2d, 
                            "rotated_ellipse": rotated_ellipse_2d}

            shape_map_3d = {"sphere": sphere_3d, 
                            "ellipsoid": ellipsoid_3d, 
                            "cube": cube_3d, 
                            "cuboid": cuboid_3d, 
                            "cylinder": cylinder_3d}

            if dim == 2:
                if shape not in shape_map_2d:
                    raise ValueError(f"Unsupported 2D shape {shape}")
                shape_fn = shape_map_2d[shape]
            
            else:
                if shape not in shape_map_3d:
                    raise ValueError(f"Unsupported 3D shape {shape}")
                shape_fn = shape_map_3d[shape]

            candidates = tree.query_ball_point(q, r=bounding_radius)

            indices = [i for i in candidates if shape_fn(pts[i])]
            distances = np.linalg.norm(pts[indices] - q, axis=1)

        # if dim == 2:
        #     ax.scatter(pts[indices, 0], pts[indices, 1], color="red", s=40)
        #     ax.scatter(q[0], q[1], color="black", marker="x", s=70)

        # else:
        #     ax.scatter(pts[indices, 0], pts[indices, 1], pts[indices, 2],
        #             color="red", s=40)
        #     ax.scatter(q[0], q[1], q[2], color="black", marker="x", s=70)

        # plt.show()
        # return indices, distances
        
        # -----------------------------
        # PLOTTING
        # -----------------------------

        fig = plt.figure(figsize=(12, 6))

        is3d = (dim == 3)

        # --- Subplot 1: full domain with neighbors ---
        if is3d:
            ax1 = fig.add_subplot(1, 2, 1, projection="3d")
            ax2 = fig.add_subplot(1, 2, 2, projection="3d")
        else:
            ax1 = fig.add_subplot(1, 2, 1)
            ax2 = fig.add_subplot(1, 2, 2)

        # ---- First subplot: original behaviour ----
        if not is3d:
            ax1.scatter(pts[:, 0], pts[:, 1], s=15, color="blue")
            ax1.scatter(pts[indices, 0], pts[indices, 1], s=40, color="red")
            ax1.scatter(q[0], q[1], color="black", marker="x", s=70)
            ax1.set_aspect("equal", "box")

        else:
            ax1.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=15, color="blue")
            ax1.scatter(pts[indices, 0], pts[indices, 1], pts[indices, 2], s=40, color="red")
            ax1.scatter(q[0], q[1], q[2], color="black", marker="x", s=70)

        # ---- Second subplot: ONLY the neighbor region ----
        nbrs = pts[indices]

        if not is3d:
            ax2.scatter(nbrs[:, 0], nbrs[:, 1], color="red", s=40)
            ax2.scatter(q[0], q[1], color="black", marker="x", s=70)
            ax2.set_aspect("equal", "box")

            # Auto zoom into neighbor region
            pad = 0.05
            ax2.set_xlim(nbrs[:,0].min()-pad, nbrs[:,0].max()+pad)
            ax2.set_ylim(nbrs[:,1].min()-pad, nbrs[:,1].max()+pad)

        else:
            ax2.scatter(nbrs[:, 0], nbrs[:, 1], nbrs[:, 2], color="red", s=40)
            ax2.scatter(q[0], q[1], q[2], color="black", marker="x", s=70)

            # Auto zoom 3D
            pad = 0.05
            ax2.set_xlim(nbrs[:,0].min()-pad, nbrs[:,0].max()+pad)
            ax2.set_ylim(nbrs[:,1].min()-pad, nbrs[:,1].max()+pad)
            ax2.set_zlim(nbrs[:,2].min()-pad, nbrs[:,2].max()+pad)

        plt.tight_layout()
        plt.show()

        return indices, distances
        
def def_grad(pts, query_point, fig, ax, bound_shape, params):

    idx, dist = find_neighbors(pts, query_point, fig, ax, shape = bound_shape, params = params, bounding_radius = np.inf, radius = None, k = None)

    Y = pts[idx, :].T
    Y_bar = np.ones_like(Y) * np.mean(Y, axis=1).reshape(-1, 1)

    M = (Y - Y_bar) @ (Y - Y_bar).T

    u = np.random.rand(Y.shape[0], Y.shape[1])
    u_bar = np.ones_like(u) * np.mean(u, axis=1).reshape(-1, 1)

    G = ((u - u_bar) @ (Y - Y_bar).T) @ np.linalg.pinv(M)
    print(G)

def main():
    os.system('cls' if os.name == 'nt' else 'clear')

    try:
        num_points = 5e4
        lower_bounds, upper_bounds = [0, 0, 0], [1, 1, 1]
        bound_shape = "cylinder"
        params = {"radius": 0.2, "height": 0.5, "roll": 0.0, "pitch": 0.0, "yaw": np.pi/4}

        pts, fig, ax = generate_points(int(num_points), lower_bounds, upper_bounds)
        query_point = [0, 0, 0]

        def_grad(pts, query_point, fig, ax, bound_shape, params)

    except ValueError as e:
        print(f"ValueError: {e}")

if __name__ == "__main__":
    main()