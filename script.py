from xarm7_lib import Robot
import numpy as np
np.set_printoptions(suppress=True)
from math import pi
from math import sin as s
from math import cos as c
from scipy.spatial.transform import Rotation, Slerp, RigidTransform # so i can get angles, i am not doing all that math
import sys
from libcapstone import LightsaberDetector
from time import sleep
import matplotlib.pyplot as plt


# set vis to True when testing on computer, otherwise set IP for real arm
# with Robot(visualize=True, open_browser=True) as robot:
#     print("meow meow meow")

robot = Robot(visualize=True, open_browser=True)

joints = robot.joint_values
vels = robot.joint_velocities

# make sure to allow for saber
kinematic_parameters = lambda q:  np.array([[0, 0, 267, q[0]],
                                            [0, -pi/2, 0, q[1]],
                                            [0, pi/2, 293, q[2]],
                                            [52.5, pi/2, 0, q[3]],
                                            [77.5, pi/2, 342.5, q[4]],
                                            [0, pi/2, 0, q[5]],
                                            [76, -pi/2, 269, q[6]]])

def return_transforms(q, saber_transform = None):
    '''returns transformation matrices for each joint'''
    transforms = np.zeros((kinematic_parameters(q).shape[0], 4, 4))

    transforms[0,:,:] = denavit_hartenberg(kinematic_parameters(q)[0, :])

    for i in range(1, kinematic_parameters(q).shape[0]):
        transforms[i, :, :] = transforms[i-1, :, :] @ denavit_hartenberg(kinematic_parameters(q)[i, :])

    if saber_transform is not None:
        return transforms @ saber_transform 
    else:
        return transforms

def denavit_hartenberg(joint_parameters):
    '''returns the transform'''
    a, alpha, d, theta = joint_parameters

    x_arr = np.array([[1, 0,        0,         a],
                      [0, c(alpha), -s(alpha), 0],
                      [0, s(alpha),  c(alpha), 0],
                      [0, 0,        0,         1]])

    z_arr = np.array([[c(theta), -s(theta), 0, 0],
                      [s(theta),  c(theta), 0, 0],
                      [0,         0,        1, d],
                      [0,         0,        0, 1]])

    return x_arr @ z_arr

def return_jacobian(q, saber_transform=None):
    '''676767676767'''
    T = return_transforms(q, saber_transform)
    p_end = T[-1, :3, 3] # xyz position of the gripper/saber tip

    J = np.zeros((6, T.shape[0])) # second dim should be 7 if no saber transform is provided, otherwise 8

    for i in range(T.shape[0]):
        z_axis = T[i, :3, 2] # z axis vector column
        origin = T[i, :3, 3] # xyz position
        J[:3, i] = np.cross(z_axis, p_end - origin) # linear velocity = z^0_{i-1} x (o_n - o_{i-1})
        J[3:, i] = z_axis # angular velocity = z^0_{i-1}
    return J

def print_current_position():
    print(return_transforms(robot.joint_values)[-1, :3, 3])

def pseudo_inverse(jacobian):
    """return left pseudoinverse"""
    # return jacobian.T @ np.linalg.inv(jacobian @ jacobian.T)
    return np.linalg.pinv(jacobian)

def move_to_coordinate(coord, rot_diff = Rotation.identity(), saber_transform=None, relative = False, steps = 10, speed = 0.6):
    '''
    Moves to a coordinate in a straight line in regards to the base frame.

    Parameters
    coord: a type (x,y,z) coordinate

    Optional
    rot_diff: how much to rotate around z (default=Rotation.identity(), no change)
    saber_transform: if a 4x4 transform is provided, the part being moved is the lightsaber tip
    relative: is the cartesian move in absolute or relative coordinated (default = False)
    steps: how many "steps" does the arm take to reach a point (default = 10
    speed: how fast idk (default = 0.6)
    '''

    # need a parameter for speed in mm/s ?
    coord = np.asarray(coord, dtype=float).T # shape stuff

    transform = return_transforms(robot.joint_values, saber_transform)[-1]

    init_pos = transform[:3, 3] #xyz

    if relative:
        end_pos = init_pos + coord # need to make sure shapes match
    else:
        end_pos = coord

    pos_diff = end_pos - init_pos

    init_rot = Rotation.from_matrix(transform[:3, :3])
    end_rot = init_rot * rot_diff

    slerp = Slerp([0, 1], Rotation.concatenate([init_rot, end_rot])) #not really sure what this is doing, but it is working

    joint_values = np.zeros((steps+1, 7))
    joint_values[0, :] = robot.joint_values

    # what is the slow part of this?
    print("solving inverse kinematics...")
    for i in range(1, steps+1):
        stepEndPos = init_pos + (pos_diff/steps)*(i)
        q = inv_kin(stepEndPos, slerp(i/steps).as_matrix(), robot.joint_values, saber_transform) # this im guessing
        # print(f"({i}/{steps})")
        joint_values[i, :] = q

    # v does not seem to make it stop jerking
    # robot.servo_joints(robot.joint_values, [0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001])

    print_current_position()
    # robot.set_joint_targets(joint_values[0], speed=speed/2, wait=True)

    # i am struggling to make the linear motion smooth, and trapezoidal
    for j in range(1, steps+1):
        # when i calculate speed like this, it goes to 472 instead of 500 for some reason
        speed = (joint_values[j]-joint_values[j-1])/1000

        # if j<0.1*steps:
        #     speed *= j/(0.1*steps)
        # elif j>0.9*steps:
        #     speed *= (steps-j)/(0.1*steps)

        print_current_position()

        robot.servo_joints(joint_values[j], speed) # not sure how to use this
        # it just stops at 470 instead of 500 if i give it a speed
        sleep(0.01)
        # robot.set_joint_targets(joint_values[j], speed=1, wait=True)


    print_current_position()

        # robot.set_joint_targets(joint_values[j], speed=speed, wait=False)

    # robot.set_joint_targets(joint_values[-1], speed=speed/2, wait=True)
    # print_current_position()
    # would the motion be faster if i save everything to a numpy array first and then iterate through?
    # bc maybe the jerking is bc of the time it is taking to compute?

def inv_kin(pos_target, rot_target, q, saber_transform = None, iters = 10000, p_tolerance=2, r_tolerance=0.05, rot_weight=100):
    # still doesnt account for joint limits

    # just does end effector. need to account for saber too

    q = np.array(q, dtype=float)
    rot_target = Rotation.from_matrix(rot_target) # turning into a Rotation object

    for k in range(iters):
        endeff_transform = return_transforms(q, saber_transform)[-1]


        p_error = pos_target - endeff_transform[:3, 3]
        r_error = (rot_target * Rotation.from_matrix(endeff_transform[:3, :3]).inv()).as_rotvec() # can't directly find difference by subtraction

        if np.linalg.norm(p_error) < p_tolerance and np.linalg.norm(r_error) < r_tolerance: # if within the tolerances, return, otherwise continue iterating
            return q

        J = return_jacobian(q, saber_transform)
        error = np.concatenate([p_error, r_error*rot_weight]) # angles are in radians here, while dimensions are in mm -- rot weight makes rotations and transforms count more equally
        J[3:] *= rot_weight  

        h = J.T @ error # negative gradient
        Jh = J@h # Jacobnian @ negative gradient = 
        alpha = alpha = (h @ h) / (Jh @ Jh + 1e-12) # got from online 

        q = q+alpha*h # angles update equation from slides

    return q

def detect(detector, color):
    points = np.zeros((100, 2, 3))

    for i in range(1, 101): # reads for 2 seconds
        reading = detector.query(color)
        points[i-1] = reading
        sleep(2/100)
    print(points)
    base_points = points[:, 0, :]
    tip_points = points[:, 1, :]

    # remove nan values

    tip_points = tip_points[~np.isnan(tip_points).any(axis=1)]
    base_points = base_points[~np.isnan(base_points).any(axis=1)]

    # a bit easier to work in mm idk
    return tip_points*1000, base_points*1000

def transform_inv(trans):
    tf = RigidTransform.from_matrix(trans)
    return tf.inv().as_matrix() # using scipy bc i wanna do less tedious math

def base_to_saber(tip_point, base_point, q, kin_params):

    saber_point_diff = tip_point - base_point
    distance = np.linalg.norm(saber_point_diff)
    z_axis = saber_point_diff/distance

    y_axis = transform(kin_params(q))[-1, :3, 2]
    x_axis = np.cross(y_axis, z_axis) # order from right hand rule


    h = np.eye(4)

    h[:3, 0] = x_axis.T
    h[:3, 1] = y_axis.T
    h[:3, 2] = z_axis.T
    h[:3, 3] = tip_point.T

    return h # i am going to assume this is correct, as the numbers the arm computer spat out when testing seemed to make sense

def home():
    measured_zero = [-0.04625704, -0.45930759,  0.09208055, -0.05188621,  0.09883064,  0.40833193, -0.053688  ] #arbitrary joints values for an xyz origin
    robot.set_joint_targets(measured_zero, wait=True) # measured these irl

arguments = sys.argv[1:] # got this online -- makes running commands and doing certain tasks easier

if len(arguments) != 1:
    print("ERROR: provide an argument for a specific task for the arm to do")
    sys.exit()

argument = arguments[0]

robot.show()

# init_pos = get_position(robot.joint_values, kinematic_parameters)

# print(f"initial position = {init_pos}")


if argument == "help":
    print("hi")
elif argument == "m1":
    # milestone 1
    move_between_points(np.array([100, 0, 0]), Rotation.identity(), kinematic_parameters, speed=0.3)
    print(np.round(get_position(robot.joint_values, kinematic_parameters)-init_pos))

    move_between_points(np.array([0, 100, 0]), Rotation.identity(), kinematic_parameters, speed=0.3)
    print(np.round(get_position(robot.joint_values, kinematic_parameters)-init_pos))

    move_between_points(np.array([0, 0, 100]), Rotation.identity(), kinematic_parameters, speed=0.3)
    print(np.round(get_position(robot.joint_values, kinematic_parameters)-init_pos))
elif argument == "m2invkintest":
    # move_between_points(np.array([-100, 0, 0]), Rotation.identity(), kinematic_parameters, speed=0.3)


    R1 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    move_between_points(np.array([500, 0, 0])-init_pos, Rotation.from_matrix(R1), kinematic_parameters, speed=0.5, absRot=True)
    print(np.round(get_position(robot.joint_values, kinematic_parameters)))

    R2 = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]])
    move_between_points(np.array([100, 0, 300]), Rotation.from_matrix(R2), kinematic_parameters, speed=0.5, absRot=True)
    print(np.round(get_position(robot.joint_values, kinematic_parameters)))

    R3 = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    move_between_points(np.array([-200, 200, -50]), Rotation.from_matrix(R3), kinematic_parameters, speed=0.5, absRot=True)
    print(np.round(get_position(robot.joint_values, kinematic_parameters)))
elif argument=="m2":
    detector = LightsaberDetector()
    robot.register_visualizer(detector)

    R1 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    move_between_points(np.array([300, 0, 0])-init_pos, Rotation.from_matrix(R1), kinematic_parameters, speed=0.5, absRot=True)
    
    ends1 = detector.query("red")
    print(ends1)

    R2 = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    move_between_points(np.array([250, -150, 200]), Rotation.from_matrix(R2), kinematic_parameters, speed=0.3)

    ends2 = detector.query("red")
    print(ends2)

    R3 = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]])
    move_between_points(np.array([0, 0, -150]), Rotation.from_matrix(R3), kinematic_parameters, speed=0.3, absRot=True)

    ends3 = detector.query("red")
    print(ends3)
elif argument=="home":
    home()
elif argument=="grasp":
    home()
    input("done homing, press enter to run")
    
    R1 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    move_between_points(np.array([300, 0, 0])-init_pos, Rotation.from_matrix(R1), kinematic_parameters, speed=0.5, absRot=True)
    robot.grip(1)
    input("put lightsaber block thing under, then press enter")
    print()
    move_between_points(np.array([0, 0, -80]), Rotation.identity(), kinematic_parameters, speed=0.3)
    robot.grip(0)
    move_between_points(np.array([0, 0, 80]), Rotation.identity(), kinematic_parameters, speed=0.3)

elif argument == "release":
    input("hold onto the lightsaber, then press enter to release")
    robot.grip(1)

elif argument=="vizplane":
    detector = LightsaberDetector()
    robot.register_visualizer(detector)

    R1 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    move_between_points(np.array([300, 0, 0])-init_pos, Rotation.from_matrix(R1), kinematic_parameters, speed=0.5, absRot=True)

    points = np.zeros((100, 2, 3))
    # print(points[1])
    for i in range(1, 101):
        reading = detector.query("red")
        points[i-1] = reading
        sleep(2/100)

    # vstack both base and tip points
    points = np.vstack((points[:, 0, :], points[:, 1, :]))

    # need to remove nan values actually
    points = points[~np.isnan(points).any(axis=1)]

    # find centroid of all the points
    com = np.sum(points, axis=0)/len(points)

    # move com to origin
    q = points-com

    # find 3x3 matrix
    Q = np.dot(q.T, q)

    # find eigenvalues and eigenvectors
    la, vectors = np.linalg.eig(Q)

    # find eigenvector of smallest eigenvalue
    plane_v = vectors.T[np.argmin(la)]

    print(com) # seems to be in meters?
    print(plane_v) # normal vector, has imaginary numbers for some reason
    
    d = np.dot(np.real(plane_v), com)
    plane = np.append(np.real(plane_v), -d)
    # print(plane)
    detector.draw_plane(plane, center=com)

elif argument=="calibrate":
    home() # there is a weird issue with homing for some reason

    # move_between_points does not go to absolute locations, it

    detector = LightsaberDetector()
    robot.register_visualizer(detector)
    color = "green"

    R1 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    move_between_points(np.array([300, 0, 200])-init_pos, Rotation.from_matrix(R1), kinematic_parameters, speed=0.3, absRot=True)

    pos1_tip, pos1_base = detect(detector, color)
    p1_t = np.mean(pos1_tip, axis=0)
    p1_b = np.mean(pos1_base, axis=0)

    R2 = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    move_between_points(np.array([250, -150, 0]), Rotation.from_matrix(R2), kinematic_parameters, speed=0.5)

    pos2_tip, pos2_base = detect(detector, color)
    p2_t = np.mean(pos2_tip, axis=0)
    p2_b = np.mean(pos2_base, axis=0)

    R3 = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]])
    move_between_points(np.array([0, 0, -150]), Rotation.from_matrix(R3), kinematic_parameters, speed=0.5, absRot=True)

    pos3_tip, pos3_base = detect(detector, color)
    p3_t = np.mean(pos3_tip, axis=0)
    p3_b = np.mean(pos3_base, axis=0)

    np.savetxt("lightsaber_calibration_data.csv", (p1_b, p1_t, p2_b, p2_t, p3_b, p3_t), delimiter=",")

elif argument == "mot":
    home()

    # print_current_position()
    move_to_coordinate((500, 0, 0), steps=100)
    # print_current_position()


robot.close()