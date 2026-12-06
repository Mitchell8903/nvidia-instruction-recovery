// task: Compute maximum of absolute values of non-zero elements (CSR, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float maxAbsValue(float value) {
    return fmaxf(fabsf(value), 0.0f);
}

extern "C" __global__ void kernel_entry(const float* values, int* rowPtr, int* colIdx, float* result, int numRows) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numRows) return;

    float maxVal = 0.0f;
    for (int k = rowPtr[tid]; k < rowPtr[tid + 1]; ++k) {
        maxVal = fmaxf(maxVal, fabsf(values[k]));
    }
    result[tid] = maxVal; // Remove __syncthreads() here
}
