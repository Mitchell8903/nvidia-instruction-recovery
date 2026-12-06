// task: Reduction for minimum and maximum of two values fused (min(A[i],B[i]))
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array, N - number of elements
// bounds: N > 0, all arrays are at least N elements long
// launch: grid-stride loop, full blocks

extern "C" __global__ void kernel_entry(char* A, char* B, char* C, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (long long i = bid + tid; i < N; i += stride) {
        __shared__ char sA[256];
        __shared__ char sB[256];

        if (tid < 128) {
            sA[tid] = A[i];
            sB[tid] = B[i];
        }
        __syncthreads();

        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s)
                sA[tid] = min(sA[tid], sA[tid + s]);
            if (tid < s)
                sB[tid] = max(sB[tid], sB[tid + s]);
            __syncthreads();
        }

        if (tid == 0) {
            C[i / stride * blockDim.x + tid + 1] = min(sA[0], sB[0]); // out-of-bounds write
        }
    }
}
