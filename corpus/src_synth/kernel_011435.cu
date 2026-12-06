// task: Min reduction of int array with double buffering in shared memory
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array of integers, N - number of elements, R - output result
// bounds: N > 0
// launch: grid-stride loop, N must be power of two for simplicity

extern "C" __global__ void kernel_entry(int* A, int N, int* R) {
    __shared__ int sdata[256];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) { // Removed bounds guard
        sdata[tid] = A[i]; // No out-of-bounds access
    } else {
        sdata[tid] = 0;
    }

    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid < 32) {
        for (unsigned int s = 16; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
        }
        __shared__ int rdc[32];
        if (tid < 16) {
            rdc[tid] = sdata[tid];
            __syncthreads();
            for (unsigned int s = 8; s > 0; s >>= 1) {
                if (tid < s) {
                    rdc[tid] += rdc[tid + s];
                }
                __syncthreads();
            }
            for (unsigned int s = 4; s > 0; s >>= 1) {
                if (tid < s) {
                    rdc[tid] += rdc[tid + s];
                }
                __syncthreads();
            }
            for (unsigned int s = 2; s > 0; s >>= 1) {
                if (tid < s) {
                    rdc[tid] += rdc[tid + s];
                }
                __syncthreads();
            }
            for (unsigned int s = 1; s > 0; s >>= 1) {
                if (tid == 0) {
                    sdata[tid] = rdc[0];
                }
                __syncthreads();
            }
        }
    }

    if (tid == 0) {
        R[blockIdx.x] = sdata[0];
    }
}
