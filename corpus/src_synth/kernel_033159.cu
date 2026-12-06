// task: Perform batched 2048-bit modular multiplication `(a*b)%m` (Montgomery)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a - input operand, short* b - pointer to array of operands, m - modulus
// bounds: a, m are positive integers, b points to an array of at least N elements where N is the number of threads in a block
// launch: one thread per element in the array

__device__ void montgomeryMultiply(const unsigned short* a, const unsigned short* b, const unsigned short* m, unsigned short* result, unsigned int N) {
    __shared__ unsigned short sharedA[2];
    __shared__ unsigned short sharedB[2];
    
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N) {
        sharedA[0] = a[index * 2];
        sharedA[1] = a[index * 2 + 1];
        sharedB[0] = b[index * 2];
        sharedB[1] = b[index * 2 + 1];
        
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        
        unsigned long long productHigh = (unsigned long long)sharedA[0] * sharedB[1];
        unsigned long long productLow = (unsigned long long)sharedA[1] * sharedB[0];
        unsigned long long carry = (productHigh + productLow) >> 2048;
        unsigned long long resultProduct = (productHigh << 2048) | (productLow & ((1ULL << 2048) - 1));
        
        unsigned long long modResult = (resultProduct % m[index]);
        result[index * 2] = (unsigned short)(modResult & 0xFFFF);
        result[index * 2 + 1] = (unsigned short)((modResult >> 16) & 0xFFFF);
    }
}

extern "C" __global__ void kernel_entry(const unsigned short* a, const unsigned short* b, const unsigned short* m, unsigned short* result, unsigned int N) {
    montgomeryMultiply(a, b, m, result, N);
}
