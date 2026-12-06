// task: Fuse fitness evaluation and position update into one kernel (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos (float pointer, input positions), vel (float pointer, input velocities), fit (float pointer, output fitness), dt (float, time step)
// bounds: grid size is n, block size is b, where 0 <= i < n and 0 <= j < b
// launch: blockDim.x = b, gridDim.x = ceil(n / b)

__device__ float evaluateFitness(float pos) {
    // Placeholder for fitness evaluation logic
    return pos * pos;
}

extern "C" __global__ void kernel_entry(float* pos, float* vel, float* fit, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return; // Bounds check

    // Shared memory for position and velocity
    extern __shared__ float s_pos[];
    extern __shared__ float s_vel[];

    s_pos[threadIdx.x] = pos[idx];
    s_vel[threadIdx.x] = vel[idx];

    __syncthreads();

    // Fitness evaluation (out-of-bounds read)
    fit[idx] = evaluateFitness(s_pos[threadIdx.x + 1]); // Out-of-bounds read

    // Position update
    s_pos[threadIdx.x] += s_vel[threadIdx.x] * dt;

    __syncthreads();

    pos[idx] = s_pos[threadIdx.x];
}
