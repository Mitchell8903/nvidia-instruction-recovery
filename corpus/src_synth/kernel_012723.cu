// task: Sparse tensor-vector multiply (3D COO, float, y=T*x, with per-thread reduction to shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   rowIdx - int*, colIdx - int*, values - float*, x - float*, y - float*
// bounds: rowIdx and colIdx are in [0, numElements)
// launch: gridDim.x * blockDim.x >= numElements

__device__ float warpReduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(int numElements, int* rowIdx, int* colIdx, float* values, float* x, float* y) {
    int tid = threadIdx.x;
    int stride = blockDim.x;
    float sum = 0.0f;

    for (int i = tid; i < numElements; i += stride) {
        if (rowIdx[i] == blockIdx.x && colIdx[i] == threadIdx.y) {
            sum += values[i] * x[colIdx[i]];
        }
    }

    __shared__ float sdata[32];
    int sidx = tid % 32;
    sdata[sidx] = warpReduce(sum);
    // Removed __syncthreads() here to introduce WAR data race
    if (sidx == 0) {
        atomicAdd(&y[blockIdx.x], sdata[sidx]);
    }
}
