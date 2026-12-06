// task: Update `double` precision particle positions using Euler integration
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dt (time step), pos (particle position), vel (particle velocity)
// bounds: pos and vel are arrays of length N, dt is a scalar
// launch: gridDim.x * blockDim.x should be at least N

__device__ void update_position(float dt, double* pos, double* vel, int idx) {
    pos[idx] += dt * vel[idx];
}

extern "C" __global__ void kernel_entry(float dt, double* pos, double* vel, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N / 2) {
        update_position(dt, pos, vel, idx);
    } else {
        __syncthreads();
    }
}
