// task: Calculate average kinetic energy (float, statistical averaging).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *vels - array of velocities
// bounds: vels is a 1D array of floats with length N
// launch: gridDim.x * blockDim.x == N

extern "C" __global__ void kernel_entry(float *vels, int N, float *avg_kinetic_energy) {
    // Shared memory for intermediate results
    extern __shared__ float shared_sum[];

    // Each thread computes the kinetic energy for one element
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        shared_sum[threadIdx.x] = 0.5f * vels[idx] * vels[idx];
    } else {
        shared_sum[threadIdx.x] = 0.0f;
    }

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write the result to global memory from thread 0 of each block
    if (threadIdx.x == 0) {
        atomicAdd(avg_kinetic_energy, shared_sum[0]);
    }
}
