// task: Calculate total kinetic energy of system (double, m*v^2, reduction)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   m - array of masses, v - array of velocities
// bounds: m and v are of equal length
// launch: grid size * block size equals the number of particles

__device__ double squared(double x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(const double* m, const double* v, double* total_kinetic_energy) {
    extern __shared__ double shared_sum[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= gridDim.x * blockDim.x - 1) { // Remove the bounds guard
        shared_sum[tid] = 0.5 * m[idx] * squared(v[idx]); // Shift the read index by +1
    } else {
        shared_sum[tid] = 0.0;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid < 32) {
        if (blockDim.x >= 512) { shared_sum[tid] += shared_sum[tid + 256]; }
        if (blockDim.x >= 256) { shared_sum[tid] += shared_sum[tid + 128]; }
        if (blockDim.x >= 128) { shared_sum[tid] += shared_sum[tid + 64]; }
        if (blockDim.x >= 64)  { shared_sum[tid] += shared_sum[tid + 32]; }
        if (blockDim.x >= 32)  { shared_sum[tid] += shared_sum[tid + 16]; }
        if (blockDim.x >= 16)  { shared_sum[tid] += shared_sum[tid + 8]; }
        if (blockDim.x >= 8)   { shared_sum[tid] += shared_sum[tid + 4]; }
        if (blockDim.x >= 4)   { shared_sum[tid] += shared_sum[tid + 2]; }
        if (blockDim.x >= 2)   { shared_sum[tid] += shared_sum[tid + 1]; }
    }

    __syncthreads();

    if (tid == 0) {
        total_kinetic_energy[blockIdx.x] = shared_sum[0];
    }
}
