// task: AES-128 MixColumns using `__funnelshift_r` for GF(2^8) multiplication
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   state[16] - 16-byte input AES block, result[16] - 16-byte output AES block
// bounds: state and result are valid pointers to 16 bytes each
// launch: grid-stride loop over state blocks, each thread processes one column

__device__ __forceinline__ unsigned char mul2(unsigned char a) {
    return (a & 0x80) ? ((a << 1) ^ 0x1b) : (a << 1);
}

extern "C" __global__ void kernel_entry(unsigned char* state, unsigned char* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 16) {
        unsigned char a = state[idx];
        __syncthreads(); // Removed
        result[idx] = mul2(a);
    }
}
