// task: Compute block-wise max reduction using `cg::thread_block_tile` (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to input data array [float], size N
// bounds: 0 <= i < N, N is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x == N

__device__ float max_reduction(float* input_data, int tid) {
    __shared__ float shared_max[32];
    shared_max[tid] = input_data[tid];

    // Removed one __syncthreads()
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) {
            shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + s]);
        }
        // Moved __syncthreads() here
        __syncthreads();
    }

    return shared_max[0];
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int N) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    float block_max = max_reduction(input_data + bid * blockDim.x, tid);

    if (tid == 0) {
        output_data[bid] = block_max;
    }
}
