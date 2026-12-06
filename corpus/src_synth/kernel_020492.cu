// task: Sum weighted exchange-correlation energy densities to get total E_xc, using atomicAdd for grid points.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float calculate_exchange_correlation(float density, float weight) {
    // Dummy implementation for demonstration; replace with actual XC calculation
    return density * weight;
}

extern "C" __global__ void kernel_entry(
    const float* densities,   // args: pointer to input densities array
    const float* weights,    // args: pointer to input weights array
    float* total_excx,       // args: pointer to output total E_xc
    int num_points           // args: number of points in the arrays
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    __shared__ float shared_total[256];
    shared_total[threadIdx.x] = calculate_exchange_correlation(densities[idx], weights[idx]);
    
    // Introduce barrier divergence
    int n = 128; // Example condition that not all threads will take the path
    if (threadIdx.x < n) {
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_total[threadIdx.x] += shared_total[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) atomicAdd(total_excx, shared_total[0]);
}
