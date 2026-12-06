// task: Pack 128-bit aHash from 16x16 boolean array using __nv_bswap64 for endianness conversion
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: pointer to 16x16 boolean array, out: pointer to packed aHash
// bounds: in is 256 bytes aligned, out is at least 8 bytes
// launch: any grid/block size

extern "C" __global__ void kernel_entry(char* in, unsigned long long* out) {
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 16 || y >= 16) return;

    unsigned long long hash = 0;
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            int index = y * 16 + x;
            if ((in[index] & (1 << j)) != 0) {
                hash |= 1ULL << (i * 16 + j);
            }
        }
    }

    if (threadIdx.x < 8) { __syncthreads(); } // Introducing barrier divergence

    out[y * blockDim.x + x] = __nv_bswap64(hash);
}
