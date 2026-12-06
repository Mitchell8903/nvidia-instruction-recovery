// task: Generate uniform double numbers (WELL1024a) per thread to global memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed - initial seed for WELL1024a generator
// bounds: none
// launch: any grid/block size, threads must be multiples of 32

__device__ unsigned int well1024a_step(unsigned long long *s) {
    unsigned int r = s[1] ^ (s[1] << 9);
    s[1] = s[2];
    s[2] = s[3];
    s[3] = ((s[3] >> 19) | (r << 13));
    return r;
}

__device__ double well1024a(unsigned long long *state, unsigned int index) {
    for (int i = 0; i < 16; ++i) {
        index += well1024a_step(state);
    }
    return __hiloint2double((unsigned)index, state[0] >> 32);
}

extern "C" __global__ void kernel_entry(unsigned long long *state, double *output, unsigned int seed) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int bidhi = (bid >> 5);
    unsigned int bidlo = (bid & 31);
    unsigned int base_index = ((long long)bidhi << 28) + ((long long)bidlo << 5) + tid;

    __shared__ unsigned long long shared_state[16];
    if (tid < 16) {
        shared_state[tid] = state[tid];
    }
    __syncthreads();

    for (int i = 0; i <= 32; ++i) { // oob read vulnerability
        output[base_index + i] = well1024a(shared_state, base_index + i);
    }
}
