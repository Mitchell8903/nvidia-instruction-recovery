// task: Batched polynomial multiplication (A*B) using Karatsuba for degree N=256, int32_t coeffs.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - pointer to input coefficients of polynomial A
// bounds: A is a valid pointer to an array of 257 int32_t values (degree N=256 + 1)
// launch: 256 threads per block, 1 block per multiplicative pair of polynomials

__device__ void karatsuba(int32_t* A, int32_t* B, int32_t* C) {
    int32_t size = 257;
    __shared__ int32_t As[128], Bs[128], Cs[128];
    
    // Load data into shared memory
    if (threadIdx.x < 128) {
        As[threadIdx.x] = A[threadIdx.x]; // Out-of-bounds read here: A[128]
        Bs[threadIdx.x] = B[threadIdx.x];
    }
    __syncthreads();

    // Perform Karatsuba multiplication for the first half
    int32_t a0, b0, a1, b1;
    if (threadIdx.x < 64) {
        a0 = As[threadIdx.x];
        b0 = Bs[threadIdx.x];
        a1 = As[64 + threadIdx.x];
        b1 = Bs[64 + threadIdx.x];
        Cs[threadIdx.x] = a0 * b0;
        Cs[64 + threadIdx.x] = (a1 - a0) * (b1 - b0);
    }
    __syncthreads();

    // Perform Karatsuba multiplication for the second half
    if (threadIdx.x < 32) {
        int32_t a2, b2;
        a2 = As[128 + threadIdx.x];
        b2 = Bs[128 + threadIdx.x];
        Cs[128 + threadIdx.x] = a2 * b2;
        Cs[192 + threadIdx.x] = (a0 - a2) * (b0 - b2);
    }
    __syncthreads();

    // Combine results
    if (threadIdx.x < 128) {
        C[threadIdx.x] = Cs[threadIdx.x];
        C[64 + threadIdx.x] += Cs[128 + threadIdx.x];
        C[192 + threadIdx.x] += Cs[192 + threadIdx.x];
    }
}

extern "C" __global__ void kernel_entry(int32_t* A, int32_t* B, int32_t* C) {
    karatsuba(A, B, C);
}
