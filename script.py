from xarm7_lib import Robot
import numpy as np
np.set_printoptions(suppress=True)
from math import pi
from math import sin as s
from math import cos as c
from scipy.spatial.transform import Rotation, Slerp, RigidTransform # so i can get angles, i am not doing all that math
import sys
from libcapstone import LightsaberDetector
import time
import matplotlib.pyplot as plt


# set vis to True when testing on computer, otherwise set IP for real arm
# with Robot(visualize=True, open_browser=True) as robot:
#     print("meow meow meow")

robot = Robot(visualize=True, open_browser=True)

rate = 100 #hz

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
        # something here is wrong
        transforms[-1] =  transforms[-1] @ saber_transform # base to tip?
        return transforms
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
    T = return_transforms(q)
    p_end = return_transforms(q, saber_transform)[-1, :3, 3] # xyz position of the gripper/saber tip

    J = np.zeros((6, T.shape[0])) # second dim should be 7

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

def trapezoid(n_step, n_pad) -> float:
    """
    servo's velocity is influenced by the distance between different positions,
    this function returns the necessary setpoints to achieve a velocity acceleration profile

    arguments:
        n_step: normalized step, ranges from (0, 1]
        n_pad: the padding in which the arm accelerates,
    """

    # need to make it so i can give it a desired accel/decel velocity

    v = 1/(1-n_pad)

    if n_step<n_pad:
        return 0.5 * v * n_step * n_step / n_pad
    if n_step>1-n_pad:
        return 1-0.5*v*(1-n_step)**2 / n_pad
    return v * (n_step - n_pad/2)

def trapezoid2(n_step, n_pad) -> float:
    """
    servo's velocity is influenced by the distance between different positions,
    this function returns the necessary setpoints to achieve a velocity acceleration profile

    arguments:
        n_step: normalized step, ranges from (0, 1]
        n_pad: the padding in which the arm accelerates,
    """

    # need to make it so i can give it a desired accel/decel velocity

    v = 1/(1-n_pad)

    return 0.5 * v * n_step * n_step / n_pad

def trapezoid3(n_step, n_pad) -> float:
    """
    servo's velocity is influenced by the distance between different positions,
    this function returns the necessary setpoints to achieve a velocity acceleration profile

    arguments:
        n_step: normalized step, ranges from (0, 1]
        n_pad: the padding in which the arm accelerates,
    """

    # need to make it so i can give it a desired accel/decel velocity

    v = 1/(1-n_pad)

    return 1-0.5*v*(1-n_step)**2 / n_pad

def trapezoid4(n_step, n_pad) -> float:
    """
    servo's velocity is influenced by the distance between different positions,
    this function returns the necessary setpoints to achieve a velocity acceleration profile

    arguments:
        n_step: normalized step, ranges from (0, 1]
        n_pad: the padding in which the arm accelerates,
    """

    # need to make it so i can give it a desired accel/decel velocity

    v = 1/(1-n_pad)

    return v * (n_step - n_pad/2)

def move_to_coordinate(coord, rot_diff = None, saber_transform=None, 
                       relative = False, rot_relative = False, speed = 50, eughhh=None):
    '''
    Moves to a coordinate in a straight line in regards to the base frame.

    Parameters
        coord: a tuple (x,y,z) coordinate
        rot_diff: how much to rotate around z (default=Rotation.identity(), no change)
        saber_transform: if a 4x4 transform is provided, the part being moved is the lightsaber tip
        relative: is the cartesian move in absolute or relative coordinated (default = False)
        steps: how many "steps" does the arm take to reach a point (default = 10
        speed: speed of arm in mm/s (default = 50)
    '''

    # need a parameter for speed in mm/s ?
    coord = np.asarray(coord, dtype=float).T # shape stuff

    transform = return_transforms(robot.joint_values, saber_transform)[-1]

    init_pos = transform[:3, 3] #xyz
    end_pos = init_pos + coord if relative else coord

    init_rot = Rotation.from_matrix(transform[:3, :3])
    end_rot = init_rot if rot_diff is None else rot_diff # if it is given, goes to the absolute position
    end_rot = init_rot*rot_diff if rot_relative else end_rot
    
    # rot diff and rot relative both not provided -> end_rot = init_rot
    # rot diff provided, rot relative not -> end_rot = rot_diff
    # both provided -> end_rot = init_rot*rot_diff

    slerp = Slerp([0, 1], Rotation.concatenate([init_rot, end_rot])) #not really sure what this is doing, but it is working

    duration = max(np.linalg.norm(end_pos - init_pos)/speed, 1) # has to take at least a second to move for safety
    steps = int(duration*rate) # the number of steps that the arm will take to get to the point

    # compute the inverse kinematics first, so motion is smoother
    joint_values = np.zeros((steps+1, 7))
    joint_values[0] = robot.joint_values
    print("solving inverse kinematics...")
    for i in range(1, steps+1):
        if eughhh == 2:
            step_size = trapezoid2(i/steps, 0.25)
        elif eughhh == 3:
            step_size = trapezoid3(i/steps, 0.25)
        elif eughhh == 4:
            step_size = trapezoid4(i/steps, 0.25)
        else:
            step_size = trapezoid(i/steps, 0.25)
        joint_values[i, :] = inv_kin(init_pos + step_size*(end_pos-init_pos), slerp(step_size).as_matrix(), joint_values[i-1, :], saber_transform)
    
    gripper_pos = np.array([return_transforms(q)[-1, :3, 3] for q in joint_values])
    gripper_vel = np.linalg.norm(np.diff(gripper_pos, axis=0), axis=1) * rate #mm/s
    
    robot.servo_joints(joint_values[0])
    period = 1/rate

    t0 = time.monotonic() # starts clock to measure delay to know how long to sleep

    for j in range(1, steps+1):
        robot.servo_joints(joint_values[j])
        delay = t0 + j*period - time.monotonic() # issue was that i was using i instead of j
        if delay>0:
            time.sleep(delay)
        else:
            print("huh")

    return gripper_vel

def inv_kin(pos_target, rot_target, q, saber_transform = None, iters = 10000, p_tolerance=0.05, r_tolerance=0.001, rot_weight=100):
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

        q = q + pseudo_inverse(J)@error

    return q

def detect(detector, color):
    points = np.zeros((100, 2, 3))

    for i in range(1, 101): # reads for 2 seconds
        reading = detector.query(color)
        points[i-1] = reading
        time.sleep(2/100)
    print(points)

    r1 = points[:, 0, :]
    r2 = points[:, 1, :]
    # this just differently detects what the tip and base are -- quite annoying
    # if closer to the gripper it is the base, if not the tip?

    # remove nan values
    r1 = r1[~np.isnan(r1).any(axis=1)]
    r2 = r2[~np.isnan(r2).any(axis=1)]

    r1 = np.mean(r1, axis=0)*1000 #mm
    r2 = np.mean(r2, axis=0)*1000

    T = return_transforms(robot.joint_values)[-1]

    d1 = np.absolute(np.linalg.norm(T[:3, 3] - r1))
    d2 = np.absolute(np.linalg.norm(T[:3, 3] - r2))

    if d1>d2: # whichever point is cloer to the gripper is the base
        return r1, r2
    else:
        return r2, r1

def transform_inv(trans):
    tf = RigidTransform.from_matrix(trans)
    return tf.inv().as_matrix() # using scipy bc i wanna do less tedious math

def gripper_to_saber(base_point, tip_point, q):

    saber_point_diff = tip_point-base_point
    distance = np.linalg.norm(saber_point_diff)
    z_axis = saber_point_diff/distance

    gripper_transform = return_transforms(q)[-1]

    y_axis = gripper_transform[:3, 1]
    y_axis = y_axis - (y_axis@z_axis)*z_axis # removing noise to make them exactly perp
    y_axis = y_axis/np.linalg.norm(y_axis)

    x_axis = np.cross(y_axis, z_axis) # order from right hand rule

    h = np.eye(4)

    h[:3, 0] = x_axis.T
    h[:3, 1] = y_axis.T
    h[:3, 2] = z_axis.T
    h[:3, 3] = tip_point.T

    # from the equation in the handout. T(base->ee)^-1 @ T(base->tip)
    return transform_inv(gripper_transform)@h

def home():
    # R1 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    # move_to_coordinate((200, 0, 0), rot_diff=Rotation.from_matrix(R1))
    robot.set_joint_targets(np.zeros(7))

def move_in_saber_space(saber_transform, rel_coord=(0,0,0), rot=None, speed=50, relative_rot=False, eughhh=None):
    # rel rot is a Rotation instance
    # saber transform should be endeff to saber
    #eughh is for smooth flourish stuff

    gripper_transform = return_transforms(robot.joint_values)[-1]
    print(gripper_transform)
    print(Rotation.from_matrix(gripper_transform[:3,:3]).as_rotvec())
    st0 = gripper_transform @ saber_transform #initial saber transform in base frame
    # ^ base to tip

    strans = np.eye(4)
    strans[:3, 3] = rel_coord # translation motion

    st1 = st0 @ strans
    st1[:3, :3] = st0[:3, :3] if rot is None else rot.as_matrix()  # if given, goes to the absolute orientation
    st1[:3, :3] = st0[:3, :3] @ rot.as_matrix() if relative_rot else st1[:3, :3]

    vel = move_to_coordinate(st1[:3, 3], Rotation.from_matrix(st1[:3, :3]), saber_transform=saber_transform, speed=speed, eughhh=eughhh)
    return vel

def detect_plane(detector, color):
    robot.register_visualizer(detector)

    points = np.zeros((100, 2, 3))

    for i in range(1, 101):
        reading = detector.query(color)
        points[i-1] = reading
        time.sleep(2/100)

    # vstack both base and tip points
    points = np.vstack((points[:, 0, :], points[:, 1, :]))

    # need to remove nan values actually
    points = points[~np.isnan(points).any(axis=1)] #* 1000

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
    
    d = np.dot(np.real(plane_v), com)
    plane = np.append(np.real(plane_v), -d)

    return plane, com


arguments = sys.argv[1:] 

if len(arguments) != 1:
    print("ERROR: provide an argument for a specific task for the arm to do")
    sys.exit()

argument = arguments[0]

robot.show()

#todo, rewrite with a better "help" and for updated motion command


# calculate saber transform, if it exists
saber_transform = np.genfromtxt("saber_transform.csv", delimiter=',')
# ^ this is endeff to saber

if argument == "help":
    print(" =-=-=- ARGUMENTS -=-=-= ")
    print("     grasp: pick up saber from extrusion")
    print("     release: lets go of saber")
    print("     calibrate: calibrates saber transform")
    print("     trajectory: moves saber tip between two pts and then slerps")
    print("     stab: moves the saber forward on its z axis")
    print("     flourish: does a thingamabob")
    print("     parry: parrys the TA's saber")
    print(" =-=-=-=-=-=-=-=-=-=-=-= ")

elif argument=="grasp":
    home()
    input("done homing, press enter to run")
    
    move_to_coordinate([300, 0, 0])
    robot.grip(1)
    input("put lightsaber block thing under, then press enter")
    move_to_coordinate([300, 0, -80])
    robot.grip(0)
    move_to_coordinate([300, 0, 50])

elif argument == "release":
    input("hold onto the lightsaber, then press enter to release")
    robot.grip(1)

elif argument=="vizplane":
    detector = LightsaberDetector()
    robot.register_visualizer(detector)
    color = "green"

    home()
    points = np.zeros((100, 2, 3))

    for i in range(1, 101):
        reading = detector.query("red")
        points[i-1] = reading
        time.sleep(2/100)

    # vstack both base and tip points
    points = np.vstack((points[:, 0, :], points[:, 1, :]))

    # need to remove nan values actually
    points = points[~np.isnan(points).any(axis=1)] #* 1000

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

    print(com) 
    print(plane_v) # normal vector, has imaginary numbers for some reason
    
    d = np.dot(np.real(plane_v), com)
    plane = np.append(np.real(plane_v), -d)

    detector.draw_plane(plane, center=com)
    input("enter")
    robot.close()

elif argument=="calibrate":
    home()

    detector = LightsaberDetector()
    robot.register_visualizer(detector)
    color = "red"

    # holding 
    R1 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    move_to_coordinate((450, 0, 250), rot_diff=Rotation.from_matrix(R1))

    p1_t, p1_b = detect(detector, color)
    q1 = robot.joint_values

    R2 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    # move_between_points(np.array([250, -150, 0]), Rotation.from_matrix(R2), kinematic_parameters, speed=0.5)
    move_to_coordinate((450, -150, 250), rot_diff=Rotation.from_matrix(R2))

    p2_t, p2_b = detect(detector, color)
    q2 = robot.joint_values

    R3 = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]])
    # # # move_between_points(np.array([0, 0, -150]), Rotation.from_matrix(R3), kinematic_parameters, speed=0.5, absRot=True)
    move_to_coordinate((550, 0, 150), rot_diff=Rotation.from_matrix(R3))
    q3 = robot.joint_values

    p3_t, p3_b = detect(detector, color)

    saber_transform1 = gripper_to_saber(p1_b, p1_t, q1)
    saber_transform2 = gripper_to_saber(p2_b, p2_t, q2)
    saber_transform3 = gripper_to_saber(p3_b, p3_t, q3)

    saber_transform = np.eye(4)
    saber_transform[:3, :3] = Rotation.from_matrix([saber_transform1[:3, :3],
                                                    saber_transform2[:3, :3],
                                                    saber_transform3[:3, :3]]).mean().as_matrix()
    
    saber_transform[:3, 3] = np.mean([saber_transform1[:3, 3],
                                    saber_transform2[:3, 3],
                                    saber_transform3[:3, 3]], axis=0)

    np.savetxt("saber_transform.csv", saber_transform, delimiter=",")
    home()

elif argument == "mot":
    home()

    R2 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    move_to_coordinate((500, 0, 250), rot_diff=Rotation.from_matrix(R2))

elif argument == "home":
    home()

elif argument == "flourish":
    home()
    print_current_position()

    rott = Rotation.from_rotvec(np.pi/4*np.array([0, 0, 1]))
    rott2 = Rotation.from_rotvec(-np.pi/2*np.array([0, 0, 1]))
    rott3 = Rotation.from_rotvec(np.pi/2*np.array([0, 0, 1]))
    rott4 = Rotation.from_rotvec(-np.pi/4*np.array([0, 0, 1]))

    move_to_coordinate((350, 0, 100))

    move_in_saber_space(saber_transform, (0, 0, 25), eughhh=2)
    move_in_saber_space(saber_transform, (0, 0, 50), rot=rott, relative_rot=True, speed=15, eughhh=4)
    move_in_saber_space(saber_transform, (0, 0, 50), rot=rott2, relative_rot=True, speed=15, eughhh=4)
    move_in_saber_space(saber_transform, (0, 0, 50), rot=rott3, relative_rot=True, speed=15, eughhh=4)
    move_in_saber_space(saber_transform, (0, 0, 25), rot=rott4, relative_rot=True, speed=15, eughhh=3)
    
    # rott = Rotation.from_rotvec(np.pi/8*np.array([0, 1, 0]))
    # rott2 = Rotation.from_rotvec(-np.pi/4*np.array([0, 1, 0]))

    # move_in_saber_space(saber_transform, (0, 0, -10), rot=rott, relative_rot=True, speed=10)
    # move_in_saber_space(saber_transform, (0, 0, -25), rot=rott2, relative_rot=True, speed=10)
    # move_in_saber_space(saber_transform, (0, 0, -10), rot=rott, relative_rot=True, speed=10)

    # rott = Rotation.from_rotvec(np.pi/4*np.array([1, 0, 0]))
    # rott2 = Rotation.from_rotvec(-np.pi/2*np.array([1, 0, 0]))

    # move_in_saber_space(saber_transform, (0, 0, -10), rot=rott, relative_rot=True, speed=10)
    # move_in_saber_space(saber_transform, (0, 0, -25), rot=rott2, relative_rot=True, speed=10)
    # move_in_saber_space(saber_transform, (0, 0, -10), rot=rott, relative_rot=True, speed=10)

    home()

    # issue was that the moves were near a singularity

elif argument == "trajectory": # works
    detector = LightsaberDetector()

    home()
    print_current_position()

    input("press enter when you are ready to draw plane")
    plane, com = detect_plane(detector, "green")
    detector.query("red")

    # temporary plane, just for testing
    # plane = np.array([0.69173041, 0.50249075, 0.51866375, -0.56215839])
    # com = np.array([0.45035942, 0.00059576, 0.12391391]) # seems to be in meters
    # need to make sure plane is actually reachable and stuff

    
    detector.draw_plane(plane, center=com) # still in meters


    plane_normal = plane[:3]/np.linalg.norm(plane[:3])
    com *= 1000 # convert to mm
    if plane_normal@com <0: plane_normal = -plane_normal # make sure plane normal points away from robot

    # find two points
    dir_vec = np.array([0, 0, 1]) - plane_normal[2]*plane_normal # direction vector connecting two points
    dir_vec = dir_vec/np.linalg.norm(dir_vec)

    p1 = com-150*dir_vec
    p2 = com+150*dir_vec # they are 300mm away

    print(p1)
    print(p2)

    vel = move_to_coordinate(p2, saber_transform=saber_transform) # move tip to point 1
    vel = np.append(vel, move_to_coordinate(p1, saber_transform=saber_transform))

    rott = Rotation.from_rotvec(np.pi/4*np.array([1, 0, 0]))
    rott2 = Rotation.from_rotvec(-np.pi/2*np.array([1, 0, 0]))
    rott3 = Rotation.from_rotvec(np.pi/4*np.array([0, 1, 0]))
    rott4 = Rotation.from_rotvec(-np.pi/4*np.array([0, 1, 0]))
    rott5 = Rotation.from_rotvec(-np.pi/4*np.array([1, 0, 0]))


    
    vel = np.append(vel, move_in_saber_space(saber_transform, (1, 1, 1),rot=rott, relative_rot=True, speed=0.5))
    vel = np.append(vel, move_in_saber_space(saber_transform, (-1, -1, -1),rot=rott2, relative_rot=True, speed=0.5))
    vel = np.append(vel, move_in_saber_space(saber_transform, (1, 1, 1),rot=rott4, relative_rot=True, speed=0.5))
    vel = np.append(vel, move_in_saber_space(saber_transform, (-1, -1, -1),rot=rott3, relative_rot=True, speed=0.5))
    vel = np.append(vel, move_in_saber_space(saber_transform, (1, 1, 1),rot=rott, relative_rot=True, speed=0.5))

    time = np.arange(0, vel.size) * 1/rate

    plt.plot(time, vel)
    plt.xlabel("Time (s)")
    plt.ylabel("Gripper Velocity (mm/s)")
    plt.grid()
    plt.show()
    # speed only properly works for direct linear motions, not rotations

    input("press enter to close")

elif argument == "stab":
    # this is easy
    home()
    move_to_coordinate((350, 0, 100))
    time.sleep(1)
    move_in_saber_space(saber_transform, (0, 0, 200), speed=200)
    move_in_saber_space(saber_transform, (0, 0, -200))
    time.sleep(1)
    home()

elif argument == "parry":
    detector = LightsaberDetector()
    robot.register_visualizer(detector)
    # just move the midpoints of the two sabers together

    # move lightsaber tip to midpoint and then move it forward half the saber's length
    home()

    p1, p2 = detect(detector, "green")

    print(p1)
    print(p2)

    ta_center = (p1 + p2)/2
    print(ta_center)

    input("press enter when ready")

    move_to_coordinate(ta_center+(125, 75, 0), saber_transform=saber_transform, speed=100)
    move_in_saber_space(saber_transform, (0, 200, 0), speed=150)
    time.sleep(0.5)

    home()


robot.close()