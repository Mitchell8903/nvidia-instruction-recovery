// task: Generate uniform random float using a per-warp PCG state (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   out - pointer to output array of floats
// bounds: out is allocated with enough space for all threads in the grid
// launch: at least one block, each thread writes one float
extern "C" __global__ void kernel_entry(float* out) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned long long seed = bid * blockDim.x + tid;

    // PCG32 constants
    const unsigned long long pcg_mult = 636413622380965728ULL;
    const unsigned long long pcg_inc = 1442695040888963407ULL;

    // Per-warp state
    __shared__ unsigned long long s_state[32];
    if (tid < 32) {
        s_state[tid] = seed;
    }
    __syncthreads();

    // PCG32 algorithm to generate a uniform random float [0, 1)
    for (unsigned int i = tid; i < blockDim.x * gridDim.x; i += blockDim.x * gridDim.y) {
        unsigned long long state = s_state[tid];
        state = state * pcg_mult + pcg_inc;
        s_state[tid] = state;
        float random_float = __double2float_rn((state >> 53) / (double)9007199254740992.0);
        out[i] = random_float;
    }
}
