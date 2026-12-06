// task: Generate uniform float numbers (WELL512a) into shared memory per block.
// injection_type: safe

#include <cuda_runtime.h>

// args:   seed: Initial seed for the WELL512a generator, must be non-zero.
// bounds: None.
// launch: Grid-stride loop over blocks, assuming 32 threads per block.

extern "C" __global__ void kernel_entry(int *out, int seed) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int nthreads = blockDim.x;

    // Shared memory to store the state of the WELL512a generator
    __shared__ unsigned int s[32];

    if (tid == 0) {
        // Initialize shared memory with the seed and a constant value
        for (int i = 0; i < 32; ++i) {
            s[i] = ((unsigned int)seed * (i + 1)) & 0xFFFFFFFF;
        }
    }
    __syncthreads();

    // Compute the index in global memory where the current thread's output will be stored
    long long idx = (long long)bid * nthreads + tid;

    // Generate uniform float numbers using WELL512a generator
    for (; idx < out[0]; idx += gridDim.x * blockDim.x) {
        unsigned int x = s[tid] ^ s[(tid + 31) & 31];
        s[tid] = ((x << 7u) ^ x) >> 9u;
        x = (s[tid] ^ s[(tid + 31) & 31]) * 0x5DEF6EEDu;

        // Normalize to [0, 1)
        float f = (float)x / 4294967296.0f;
        out[idx] = __int_as_float(__float_as_int(f));
    }
}
