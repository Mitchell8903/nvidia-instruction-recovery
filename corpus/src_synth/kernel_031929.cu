// task: Perform a reduction to find minimum gap distance on a link (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_ptr: pointer to array of distances, n: number of distances
// bounds: n > 0
// launch: grid-stride loop over elements

__device__ float min_distance(float a, float b) {
    return (a < b) ? a : b;
}

extern "C" __global__ void kernel_entry(const float* input_ptr, int n, float* output_ptr) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Load shared memory
    extern __shared__ float sdata[];
    sdata[threadIdx.x] = input_ptr[idx];
    __syncthreads();

    // Reduction within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] = min_distance(sdata[threadIdx.x], sdata[threadIdx.x + s]);
        }
        __syncthreads();
    }

    // Write result for this block
    if (threadIdx.x == 0) {
        output_ptr[blockIdx.x] = sdata[0];
    }
}
