// task: Romberg Integration (first Richardson step) for float error function (erf(x)) with per-block partial sums to global memory with explicit L1 cache hints
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data[gridDim.x * blockDim.x] - float array containing the x values for erf(x)
// bounds: gridDim.x * blockDim.x must be a power of 2, input_data is accessed without boundary checks
// launch: launch with equal number of blocks and threads, grid size must be a power of 2

extern "C" __global__ void kernel_entry(float* output, const float* input_data) {
    extern __shared__ float shared[];
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Load data into shared memory with L1 cache hint
    if (tid < blockDim.x) {
        shared[tid] = __ldca(&input_data[bid * blockDim.x + tid]);
    }
    
    // Remove the syncthreads here to introduce a race condition
    // __syncthreads();

    // Perform grid-stride reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (tid == 0) {
        output[bid] = shared[0];
    }
}
