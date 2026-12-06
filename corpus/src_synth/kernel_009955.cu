// task: Generate uniform floats using Mersenne Twister MTGP32 per thread.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   none
// bounds: none
// launch: any grid/block size

__device__ unsigned int mtgp_next_state(unsigned long long *mt, const unsigned int state_size) {
    unsigned int y = mt[state_size - 1];
    for (int i = state_size - 2; i >= 0; --i) {
        y ^= mt[i] >> 35;
        mt[i] = mt[i + 1] ^ (y * 1664525UL) ^ ((y << 18) & 0xFFFFFFFF);
    }
    return y;
}

__device__ float mtgp_gen_float(unsigned long long *mt, const unsigned int state_size) {
    unsigned int y = mtgp_next_state(mt, state_size);
    return (float)y * (1.0f / 4294967295.0f);
}

extern "C" __global__ void kernel_entry() {
    extern __shared__ unsigned long long mt[];
    const unsigned int state_size = 32;
    const unsigned int tid = threadIdx.x;

    // Initialize MTGP32 state
    if (tid < state_size) {
        mt[tid] = 0x8B4D6795UL * tid + 1;
    }
    
    __syncthreads();

    while (true) {
        float random_value = mtgp_gen_float(mt, state_size);
        
        // Introduce barrier divergence
        if (tid % 2 == 0) {
            __syncthreads();
        }
        
        // Use the random value here
        __syncthreads();
    }
}
