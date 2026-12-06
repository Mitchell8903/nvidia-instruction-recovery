// task: Collect ant tour lengths from all blocks using a device-wide reduction (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* tour_lengths, // Pointer to the tour lengths array
    float* block_results,      // Output array for each block's result
    int num_blocks)             // Number of blocks
{
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_blocks)
        return;

    float min_length = __shfl_sync(0xFFFFFFFF, tour_lengths[tid], 0);
    __syncthreads();

    block_results[blockIdx.x] = min_length; // Non-atomic write
}
