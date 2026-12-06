// task: Perform 2D sum reduction of column-integrated water vapor over irregular regions using atomic adds (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int* indices, int* lengths, int num_regions) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Initialize partial sum for this thread
    float partial_sum = 0.0f;

    // Iterate over the regions assigned to this block
    for (int i = bid; i < num_regions; i += gridDim.x) {
        int start = indices[i];
        int length = lengths[i];

        // Bounds check for input array access
        if (start + tid < length) {
            partial_sum += input[start + tid];
        }
    }

    // Reduce partial sums within the block
    __shared__ float shared_sum[256];
    int s_idx = threadIdx.x;
    shared_sum[s_idx] = partial_sum;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (s_idx < s) {
            shared_sum[s_idx] += shared_sum[s_idx + s];
        }
    }

    // Move the syncthreads before writing to global memory
    __syncthreads();

    // Write the result for this block to global memory
    if (threadIdx.x == 0) {
        atomicAdd(&output[blockIdx.x], shared_sum[0]);
    }
}
