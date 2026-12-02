import numpy as np
import matplotlib.pyplot as plt

def trapezoid(n_step, n_pad=0.2) -> float:
    """
    returns float for creating a trapezoid velocity profile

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

p0 = 0
p1 = 50 # mm

speed = 5 #mm/s
rate = 100 #hz

duration = max((p1-p0)/speed, 1) # min speed is 1 sec
# 10 s

num_steps = int(duration*rate)
# num_steps = 10 * 100 = 1000

pos = np.zeros((5,num_steps))
vels = np.zeros((5,num_steps))

pads = np.array([0.025, 0.05, 0.1, 0.2, 0.4])
time = np.arange(num_steps)/rate

for z in range(pads.size):
    for k in range(1, num_steps+1):
        normalized_step = k/num_steps
        s = trapezoid(normalized_step, pads[z])
        pos[z, k-1] = s*(p1-p0)

    for q in range(1, num_steps):
        # calculate velocity
        vels[z, q-1] = (pos[z, q]-pos[z, q-1])*rate

    plt.plot(time, vels[z, :])

plt.grid()

plt.legend(pads)
plt.show()
    
