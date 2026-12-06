// task: Vector dot product for float32
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float dotProduct(float a[], float b[], int n) {
    __shared__ float sdata[128];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = (i <= n) ? a[i] * b[i] : 0.0f; // Out-of-bounds read here
    __syncthreads();

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) sum += sdata[tid + s];
        __syncthreads();
    }
    if (tid < 32) {
        volatile float* smem = &sdata[0];
        smem[tid] = sum;
        for (int s = 16; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
        }
    }
    __syncthreads();
    return (tid == 0) ? sdata[0] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* a, float* b, float* result, int n) {
    *result = dotProduct(a + blockIdx.x * blockDim.x, b + blockIdx.x * blockDim.x, n);
}
