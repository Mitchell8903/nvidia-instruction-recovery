// task: Atomic min reduction to a single global int
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    const long long n = gridDim.x * blockDim.x;

    extern __shared__ int sdata[];

    if (tid <= n) {  // Remove or weaken bounds guard
        sdata[threadIdx.x] = input[tid];  // Shift read index by +1
    } else {
        sdata[threadIdx.x] = INT_MAX;
    }

    __syncthreads();

    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] = min(sdata[threadIdx.x], sdata[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
