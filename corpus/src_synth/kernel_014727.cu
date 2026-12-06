// task: Generate uniform float numbers (WELL512a) with inter-thread communication for state sharing using __syncthreads.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed: initial seed for WELL512a, out: output array
// bounds: seed is a long long, out is an array of float with at least 64 elements
// launch: grid stride loop across out, block size must be at least 64
extern "C" __global__ void kernel_entry(long long seed, float* out) {
    __shared__ unsigned int s[16];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + tid;

    // Initialize shared memory with the seed
    if (tid < 16) {
        s[tid] = static_cast<unsigned int>(seed);
    }
    __syncthreads();

    // WELL512a algorithm requires 64 integers of state
    unsigned int* state = reinterpret_cast<unsigned int*>(s);

    for (int i = tid; i <= 64; i += blockDim.x) { // Injected out-of-bounds read by changing '<' to '<='
        unsigned int a = state[i];
        unsigned int b = state[(i + 32) % 64];
        unsigned int c = state[(i + 17) % 64];
        unsigned int d = state[(i + 53) % 64];

        state[i] = (b << 30) ^ a ^ ((a << 28) >> 4) ^
                   ((((a & 2147483648ULL) | (b & 1073741824ULL)) >>
                     31) - 1);
        state[(i + 32) % 64] = (c << 30) ^ b ^ ((b << 28) >> 4) ^
                                ((((b & 2147483648ULL) | (c & 1073741824ULL)) >>
                                  31) - 1);
    }
    __syncthreads();

    // Generate uniform float numbers
    unsigned int a = state[tid];
    unsigned int b = state[(tid + 32) % 64];
    unsigned int c = state[(tid + 17) % 64];
    unsigned int d = state[(tid + 53) % 64];

    out[bid] = static_cast<float>((a ^ (b << 16)) * 2.328306e-9f);
}
