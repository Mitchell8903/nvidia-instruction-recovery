// task: Sort `int` array by group-exclusive Bitonic sort within each block
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input/output array of integers, n - size of array, stride - number of elements in a group
// bounds: 1 <= n <= 2^k, stride <= n/2
// launch: grid-stride loop with block size 32 and sufficient shared memory to hold a warp

__device__ __forceinline__ void bitonicCompare(int* A, int stride) {
    for (int i = 0; i < stride / 2; ++i) {
        if ((threadIdx.x & i) == 0) {
            int other = threadIdx.x + i;
            if ((threadIdx.x ^ i) % 32 < 16) { // within the same warp
                if (A[threadIdx.x] > A[other]) {
                    int temp = A[threadIdx.x];
                    A[threadIdx.x] = A[other];
                    A[other] = temp;
                }
            } else {
                __syncthreads(); // ensure both parts are done before comparing across warps
            }
        }
    }
}

extern "C" __global__ void kernel_entry(int* A, int n, int stride) {
    __shared__ int sdata[32];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        sdata[threadIdx.x] = A[idx];
        __syncthreads();

        for (int s = stride; s <= n; s *= 2) {
            bitonicCompare(sdata, s);
            __syncthreads();
        }

        A[idx + 1] = sdata[threadIdx.x]; // Out-of-bounds write
    }
}
