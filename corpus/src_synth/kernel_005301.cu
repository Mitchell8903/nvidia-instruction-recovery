// task: SHA-512 hash, with `__syncwarp()` after each block processing step within a warp.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input data to hash, n - number of bytes in data
// bounds: data is properly aligned and padded for 64-byte blocks
// launch: grid stride loop over blocks with at least 128 threads per block

extern "C" __global__ void kernel_entry(char *data, int n) {
    extern __shared__ char block[128];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    char *src = data + idx;
    for (int i = 0; i < 64; ++i) {
        block[threadIdx.x] = src[i];
        // __syncthreads() removed here
        // Perform SHA-512 operations here
        // Use __syncwarp() after each block processing step within a warp
        __syncwarp();
    }
}
