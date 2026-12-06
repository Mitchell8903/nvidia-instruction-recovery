// task: Batched element-wise power (C_b[i]=A_b[i]^B_b[i])
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_b: Input array of base values, B_b: Input array of exponent values, C_b: Output array for results
// bounds: None (assumes arrays are properly allocated and initialized)
// launch: 1D grid with block size of at least the number of elements in the arrays

extern "C" __global__ void kernel_entry(float* A_b, float* B_b, float* C_b, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) {
        return;
    }
    
    // Remove the syncthreads() to introduce WAR data race
    // __syncthreads();
    
    float result = powf(A_b[idx], B_b[idx]);
    C_b[idx] = result;  // Read and write are swapped, introducing a WAR race condition
}
