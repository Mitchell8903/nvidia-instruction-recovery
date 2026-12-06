// task: Update particle positions using a simplified integration scheme (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos: particle positions (output), vel: velocities, acc: accelerations, dt: time step
// bounds: pos, vel, acc have same dimensions, dt is scalar
// launch: grid-stride loop over particles

__device__ double clamp(double value, double min_val, double max_val) {
    return fmin(fmax(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(double* pos, const double* vel, const double* acc, double dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    if (threadIdx.x % 2 == 0) __syncthreads();
    
    pos[idx] += vel[idx] * dt;
    pos[idx] = clamp(pos[idx], -1.0e9, 1.0e9);
}
