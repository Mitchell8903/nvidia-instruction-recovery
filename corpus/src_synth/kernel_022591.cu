// task: Select the best ant out of a warp using __shfl_xor_sync (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   ants: array of float representing ant scores
// bounds: ants is at least 32 elements long, indices are in bounds
// launch: 1 block with 32 threads

extern "C" __global__ void kernel_entry(float* ants) {
    unsigned int idx = threadIdx.x;
    unsigned int mask = 0xFFFFFFFF;

    // Perform a reduction using shuffle operations
    for (int stride = 16; stride > 0; stride >>= 1) {
        float neighbor = __shfl_xor_sync(mask, ants[idx], stride);
        if (idx >= stride && neighbor > ants[idx]) {
            ants[idx] = neighbor;
        }
    }

    // Remove the synchronization barrier to introduce a raw data race
    __syncthreads();

    // The best ant in the warp is now in thread 0
}
