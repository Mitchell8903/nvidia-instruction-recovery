// task: Compute effective thermal conductivity (double, volume-weighted average)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* conductivity,
    const double* volumes,
    double* result,
    int num_elements) {
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    __shared__ double shared_conductivity[256];
    shared_conductivity[threadIdx.x] = conductivity[idx] * volumes[idx];
    // Removed the following syncthreads to introduce WAR race
    // __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_conductivity[threadIdx.x] += shared_conductivity[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, shared_conductivity[0]);
    }
}
