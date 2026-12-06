// task: Romberg Integration (first Richardson step) for float x times sine x (x*sin(x)) with shared memory reduction with loop unrolling
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ __forceinline__ float sin_x(float x) {
    return sinf(x);
}

extern "C" __global__ void kernel_entry(int n, float* input, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    extern __shared__ float sdata[];
    if (idx < n / 2) {
        sdata[threadIdx.x] = input[idx] * sin_x(input[idx]);
    }
    if (threadIdx.x % 2 == 0) { // Introduce divergence
        __syncthreads();
    }

    int ix = threadIdx.x;
    while (ix < blockDim.x / 4) {
        sdata[ix] += sdata[ix + blockDim.x / 4];
        sdata[ix] += sdata[ix + blockDim.x / 2];
        sdata[ix] += sdata[ix + blockDim.x / 4];
        ix *= 2;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
