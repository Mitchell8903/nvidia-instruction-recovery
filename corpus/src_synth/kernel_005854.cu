// task: Big integer modulo (A % B) for 3072-bit values, returning remainder.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ unsigned short mod_bit(unsigned short a, unsigned short b) {
    return a % b;
}

extern "C" __global__ void kernel_entry(const unsigned short *A, const unsigned short *B, unsigned short *result) {
    unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned short a_val = A[idx];
    unsigned short b_val = B[idx];
    
    if (threadIdx.x < 8) {  // Introduce divergence
        __syncthreads();  // Barrier inside the if block
    }
    
    if (idx < 15) {
        result[idx] = mod_bit(a_val, b_val);
    }
}
