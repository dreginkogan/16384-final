def test_forward_kinematics(kin_params):
    '''goes through the test cases on the assignment pdf'''
    test_cases = np.array([[0, 0, 0, 0, 0, 0, 0],
                            [0, 0.5, 0, 1.2, 0, 0.7, 0],
                            [0.5, -0.5, 0.3, 1.0, -0.4, 0.8, 0.2],
                            [-0.8, 0.6, 1.0, 1.5, 0.5, 1.0, -1.2]])

    print()
    print("==== TESTING GRIPPER TRANSFORMS ====")
    for i in range(test_cases.shape[0]):
        print()
        print(f"= CONFIGURATION {i} =")
        print()
        print("Joint Angles:")
        print(test_cases[i])
        print()
        print("Expected Gripper Transform:")
        trans = transform(kin_params(test_cases[i]))[-1]
        print(trans.round(2))

    print()


def transform(kin_params):
    '''returns transformation matrices for each joint'''
    transforms = np.zeros((kin_params.shape[0], 4, 4))

    transforms[0, :, :] = denavit_hartenberg(kin_params[0, :])

    for i in range(1, kin_params.shape[0]):
        transforms[i, :, :] = transforms[i-1, :, :] @ denavit_hartenberg(kin_params[i, :])

    return transforms


# def move_between_points(diff, rot_diff, kinematic_parameters, steps=10, speed=0.6, absRot = False):

#     diff = np.asarray(diff, dtype=float)
#     initT = transform(kinematic_parameters(robot.joint_values))[-1]

#     startPos = initT[:3, 3]
#     startRot = Rotation.from_matrix(initT[:3, :3])

#     if absRot:
#         rotGoal = rot_diff
#     else:
#         rotGoal = startRot * rot_diff

#     slerp = Slerp([0, 1], Rotation.concatenate([startRot, rotGoal])) #not really sure what this is doing, but it is workingg

#     for i in range(1, steps+1):
#         stepEndPos = startPos + (diff/steps)*(i)
#         # stepEndRot = startRot + (rot_diff/steps)*(i)

#         # robot.set_joint_targets(robot.joint_values+joint_vels, speed, wait=True)


#         q = inv_kin(stepEndPos, slerp(i/steps).as_matrix(), kinematic_parameters, robot.joint_values)
#         robot.set_joint_targets(q, speed=speed, wait=False) if i<steps else robot.set_joint_targets(q, speed=speed, wait=True)