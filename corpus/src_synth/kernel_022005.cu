// task: Perform a block-level reduction to find the most diverse individual.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input data (float*), n: number of elements (int)
// bounds: n >= 1, n <= 2^31-1
// launch: at least ceil(n / blockDim.x) blocks

__device__ float max_diversity(float a, float b) {
    return fabs(a - b);
}

extern "C" __global__ void kernel_entry(const float* data, float* result, int n) {
    extern __shared__ float s_data[];
    
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long gid = (long long)bid * blockDim.x + tid;
    const long long grid_size = blockDim.x * gridDim.x;

    // Load data into shared memory
    if (gid < n) {
        s_data[tid] = data[gid];
    } else {
        s_data[tid] = -1.0f; // Sentinel value for out-of-bounds
    }

    // Block-level reduction to find the most diverse individual
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            float diff = max_diversity(s_data[tid], s_data[tid + s]);
            s_data[tid] = diff;
        }
    }

    // Remove the syncthreads here to introduce a race
    // __syncthreads();

    // Write the result for this block
    if (tid == 0) {
        result[bid] = s_data[0];
    }
}
