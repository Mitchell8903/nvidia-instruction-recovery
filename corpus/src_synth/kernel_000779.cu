// task: CSR SpMV with gather of non-zero values into shared memory before scatter to y (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* rowPtr, int* colIdx, float* val, float* x, float* y, int rows, int cols) {
    extern __shared__ float sharedVal[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x;

    float localSum = 0.0f;

    for (int row = bid; row < rows; row += gridDim.x) {
        const int start = rowPtr[row];
        const int end = rowPtr[row + 1];

        for (int i = tid; i < end - start; i += stride) {
            int idx = start + i;
            localSum += val[idx] * x[colIdx[idx]];
        }

        // Removed __syncthreads() here
    }

    if (tid == 0) {
        sharedVal[bid] = localSum;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedVal[tid] += sharedVal[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&y[bid], sharedVal[0]);
    }
}
