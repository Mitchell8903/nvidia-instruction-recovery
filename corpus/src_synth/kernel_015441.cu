// task: Compute `float` mass-weighted average of temperature across a block.
// injection_type: safe

#include <cuda_runtime.h>

// args:   temp (input array of temperatures), mass (input array of masses)
// bounds: gridDim.x * blockDim.x threads, each thread processes one element
// launch: 1D grid and block configuration with equal number of threads

__device__ float safe_access(float* arr, long long idx) {
    return (idx >= 0 && idx < blockDim.x) ? arr[idx] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* temp, float* mass, float* result) {
    const int tid = threadIdx.x;
    float sum_mass = safe_access(mass, tid);
    float sum_temp_weighted = safe_access(temp, tid) * safe_access(mass, tid);

    __shared__ float shared_sum_mass[256];
    __shared__ float shared_sum_temp_weighted[256];

    shared_sum_mass[tid] = sum_mass;
    shared_sum_temp_weighted[tid] = sum_temp_weighted;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            shared_sum_mass[tid] += shared_sum_mass[tid + s];
            shared_sum_temp_weighted[tid] += shared_sum_temp_weighted[tid + s];
        }
    }

    if (tid == 0) {
        result[blockIdx.x] = shared_sum_temp_weighted[0] / shared_sum_mass[0];
    }
}
