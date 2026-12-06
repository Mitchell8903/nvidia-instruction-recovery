// task: Inclusive prefix sum of 1D double array using shared memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    extern __shared__ double sdata[];
    sdata[threadIdx.x] = (idx < n) ? input[idx] : 0.0;
    __syncthreads();

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    output[idx] = sdata[0];
}
