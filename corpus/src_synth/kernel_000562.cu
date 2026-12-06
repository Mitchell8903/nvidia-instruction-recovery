// task: ELL SpMV for half (y=A*x)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 256

extern "C" __global__ void kernel_entry(int* rowPtr, short* colInd, float* values, float* x, float* y, int numRow) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int globalIdx = bid * THREADS_PER_BLOCK + tid;

    __shared__ float sharedValues[THREADS_PER_BLOCK];
    __shared__ short sharedColInd[THREADS_PER_BLOCK];

    if (tid < numRow) {
        sharedValues[tid] = 0.0f; // WAW race introduced here
    }
    __syncthreads();

    for (int i = rowPtr[tid]; i < rowPtr[tid + 1]; ++i) {
        const int col = colInd[i];
        if (col >= globalIdx && col < globalIdx + THREADS_PER_BLOCK) {
            sharedValues[tid] += values[i];
        }
    }
    __syncthreads();

    float sum = 0.0f;
    for (int i = tid; i < THREADS_PER_BLOCK; i += blockDim.x) {
        sum += sharedValues[i];
    }
    __syncthreads();

    if (tid == 0) {
        y[bid] = sum * x[globalIdx];
    }
}
