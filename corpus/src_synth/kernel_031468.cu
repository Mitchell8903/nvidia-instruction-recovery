// task: Initialize random seed for each cell (int, using blockIdx and threadIdx with a hash)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *output, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long linearIdx = idx;

    if (linearIdx >= width * height) return;

    // Hash function to generate a seed based on block and thread indices
    unsigned long long seed = blockIdx.x * 1024 + threadIdx.x;
    seed ^= linearIdx;

    output[linearIdx + 1] = static_cast<int>(seed);  // OOB read: shifted by +1
}
