// task: Update agent position using Runge-Kutta 4th order (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos(double[3]): current position of the agent, vel(double[3]): current velocity of the agent, acc(double[3]): acceleration due to forces on the agent
// bounds: none
// launch: grid-stride loop over each dimension of the position array with block size 1x1x1

__device__ void runge_kutta_step(double* pos, double* vel, const double* acc, float dt) {
    double k1[3], k2[3], k3[3], k4[3];
    
    for (int i = 0; i < 3; ++i) {
        k1[i] = vel[i];
        k2[i] = vel[i] + acc[i] * dt / 2.0;
        k3[i] = vel[i] + acc[i] * dt / 2.0;
        k4[i] = vel[i] + acc[i] * dt;
        
        pos[i] += (k1[i] + 2*k2[i] + 2*k3[i] + k4[i]) * dt / 6.0;
    }
}

extern "C" __global__ void kernel_entry(double* pos, double* vel, const double* acc, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (threadIdx.x < 3) {  // Change this line
        runge_kutta_step(pos + idx * 3, vel + idx * 3, acc + idx * 3, dt);
    }
}
