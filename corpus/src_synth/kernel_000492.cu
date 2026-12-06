// task: Vector max reduction (float) using block-wide cooperative groups
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float max_val = input[idx];

    // Block-wide cooperative groups for max reduction
    unsigned block_size = blockDim.x;
    unsigned group_id = threadIdx.x / warpSize;
    unsigned group_offset = group_id * warpSize;

    __shared__ float shared_max[32];
    if (threadIdx.x < 32) {
        shared_max[threadIdx.x] = max_val;
        // Removed __syncthreads()
    }

    for (unsigned offset = warpSize / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            shared_max[threadIdx.x] = fmaxf(shared_max[threadIdx.x], shared_max[threadIdx.x + offset]);
        }
        // Removed __syncthreads()
    }

    if (threadIdx.x == 0) {
        shared_max[0] = fmaxf(shared_max[0], shared_max[16]);
        shared_max[8] = fmaxf(shared_max[8], shared_max[24]);
        shared_max[4] = fmaxf(shared_max[4], shared_max[12]);
        shared_max[2] = fmaxf(shared_max[2], shared_max[6]);
        shared_max[1] = fmaxf(shared_max[1], shared_max[3]);

        if (group_id < 8) {
            shared_max[group_offset] = fmaxf(shared_max[group_offset], shared_max[group_offset + 8]);
            shared_max[group_offset] = fmaxf(shared_max[group_offset], shared_max[group_offset + 4]);
            shared_max[group_offset] = fmaxf(shared_max[group_offset], shared_max[group_offset + 2]);
            shared_max[group_offset] = fmaxf(shared_max[group_offset], shared_max[group_offset + 1]);
        }
    }

    __syncthreads();

    if (group_id == 0) {
        output[blockIdx.x] = shared_max[0];
    }
}
