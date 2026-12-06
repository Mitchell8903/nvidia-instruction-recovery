// task: Generate uniform doubles using Mersenne Twister MTGP64 per thread.
// injection_type: safe

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(double *output, unsigned long long seed) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long state[2] = {seed + 2 * tid, seed + 2 * tid + 1};
    
    // Initialize shared memory
    __shared__ unsigned long long s_state[2];
    if (threadIdx.x < 2) {
        s_state[threadIdx.x] = state[threadIdx.x];
    }
    __syncthreads();
    
    // Mersenne Twister MTGP64 algorithm
    for (int i = 0; i < 32; ++i) {
        unsigned long long y = s_state[0] ^ (s_state[1] >> 35);
        s_state[0] = s_state[1];
        s_state[1] = (s_state[1] << 49) ^ (y * 5489795693206394856ULL);
    }
    
    // Normalize to [0, 1)
    double result = (double)s_state[0] * (1.0 / 18446744073709551616.0);
    
    // Store the result
    if (tid < blockDim.x * gridDim.x) {
        output[tid] = result;
    }
}
