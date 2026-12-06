// task: Romberg Integration (first Richardson step) for float semicircle top half (sqrt(1-x^2)) with shared memory reduction using __fmaf for evaluation
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float fmaf_safe(float a, float b, float c) {
    return __fmaf_rn(a, b, c);
}

extern "C" __global__ void kernel_entry(int N, const float* x, const float* y, float* result) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i <= N) { // Out-of-bounds write vulnerability
        sdata[tid] = fmaf_safe(x[i], y[i], 0.0f);
    } else {
        sdata[tid] = 0.0f;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[blockIdx.x] = sdata[0];
    }
}
