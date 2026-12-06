// task: Pack 128-bit wHash from 16x16 binary wavelet coefficients using warp intrinsics
// injection_type: divergent_thread

// args:   d_out: output buffer (char*), src: input buffer (const char*)
// bounds: None
// launch: Grid-stride loop, 128 threads per block

#include <cuda_runtime.h>

__device__ void packWHash(char* __restrict__ out, const char* __restrict__ in) {
    unsigned int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= 65536) return; // Assuming max 16x16 block for simplicity

    __shared__ char s_buf[128];

    // Load data into shared memory
    s_buf[threadIdx.x] = in[idx];
    __syncthreads();

    // Pack 16-bit wHash from 16x16 binary wavelet coefficients using warp intrinsics
    unsigned short whash = 0;
    if (threadIdx.x < 16) {
        for (int i = 0; i < 16; ++i) {
            if (s_buf[i] == '1') {
                whash |= (1 << (15 - i));
            }
        }
    }

    // Store packed wHash to global memory
    out[idx / 2] = (char)(whash & 0xFF);
    out[idx / 2 + 65536] = (char)((whash >> 8) & 0xFF);
}

extern "C" __global__ void kernel_entry(char* d_out, const char* src) {
    packWHash(d_out, src);
}
