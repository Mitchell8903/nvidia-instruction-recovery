// task: Romberg Integration (first Richardson step) for double x times sine x (x*sin(x)) with global atomic sum with explicit L1 cache hints
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: input array of x values, sin_x: input array of sine(x) values, result: output global atomic sum
// bounds: x and sin_x must have at least (gridDim.x * blockDim.x) elements
// launch: 1D grid with sufficient threads for all elements

extern "C" __global__ void kernel_entry(const double* x, const double* sin_x, double* result) {
    extern __shared__ double shared[];
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Calculate local value
    double local_value = x[idx] * sin_x[idx];
    
    // Load to shared memory with L1 cache hint
    shared[threadIdx.x] = local_value;
    // __syncthreads();  // Removed synchronization barrier

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] += shared[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result to global memory using atomic add
    if (threadIdx.x == 0) atomicAdd(result, shared[0]);
}
