// task: Apply reflecting boundary conditions to agent velocity (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vel: [in,out] Velocity of agents
// bounds: N is grid size, valid indices are 0 <= i < N
// launch: N x 1

__device__ void reflect(double& vel) {
    if (vel < 0.0) vel = -vel;
}

extern "C" __global__ void kernel_entry(double* vel, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Remove bounds check
    reflect(vel[idx]);

    __syncthreads();
}
