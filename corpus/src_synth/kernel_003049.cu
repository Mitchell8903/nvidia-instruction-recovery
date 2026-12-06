// task: Merge per-block radiance contributions using shared memory reduction (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   output: pointer to store the merged result, input: pointer to block's radiance contributions, num_threads: number of threads in the block
// bounds: num_threads > 0, num_threads <= warpSize
// launch: (blockDim.x == blockDim.y == 1), (gridDim.x * blockDim.x) * sizeof(float)
extern "C" __global__ void kernel_entry(float* output, const float* input, int num_threads) {
    extern __shared__ float s_data[];

    // Load data into shared memory
    int tid = threadIdx.x;
    s_data[tid] = (tid < num_threads) ? input[tid] : 0.0f;
    __syncthreads();

    // Shared memory reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    // Write the result to global memory
    output[blockIdx.x] = s_data[0];  // WAW race vulnerability introduced here
}
