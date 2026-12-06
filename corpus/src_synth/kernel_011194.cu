// task: Compute cumulative sum of double column using block-level reduction and __shfl_up_sync.
// injection_type: raw_data_race

// args:   A - input array of doubles, N - number of elements in A
// bounds: N > 0
// launch: min(256, N), 1, 1

#include <cuda_runtime.h>

__device__ double shfl_up_sync(double val, unsigned int delta) {
    return __shfl_up_sync(0xFFFFFFFF, val, delta);
}

extern "C" __global__ void kernel_entry(const double *A, double *result, int N) {
    __shared__ double sdata[256];
    
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        sdata[tid] = A[i];
    } else {
        sdata[tid] = 0.0;
    }

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += shfl_up_sync(sdata[tid], s);
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[blockIdx.x] = sdata[0];
    }
}
