// task: Pack 64-bit aHash from 8x8 boolean array using per-warp bit packing
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data[64]: input 8x8 boolean array
// bounds: data is always 64 elements long
// launch: gridDim.x * blockDim.x should be at least 32 to ensure all threads are utilized

extern "C" __global__ void kernel_entry(const char* data, char* result) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    // Initialize the packed value
    char packed = 0;

    // Per-warp bit packing
    for (unsigned int i = 0; i < 8; ++i) {
        unsigned int row = idx / 8 + i;
        unsigned int col = idx % 8;
        if (data[row * 8 + col]) {
            packed |= 1 << (7 - i);
        }
    }

    // Remove the synchronization barrier
    __syncthreads();

    // Write the packed value to global memory
    result[idx] = packed;
}
