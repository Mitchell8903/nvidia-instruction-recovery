// task: Convert CSR to ELL format (float, with padding)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   values: input float* CSR values array
//         rowPtr: input int* CSR row pointer array
//         colIdx: input int* CSR column index array
//         numNonZeros: int input number of non-zero elements
//         ellPtr: output long long* ELL format pointer array
//         ellVal: output float* ELL format values array
//         maxRowLen: int input maximum row length for ELL format
// bounds: numNonZeros <= gridDim.x * blockDim.x, maxRowLen > 0
// launch: gridDim.x = ceil(numNonZeros / blockDim.x), blockDim.x = min(maxRowLen, blockDim.x)

__device__ __forceinline__ void safeWrite(long long* ptr, float value) {
    if (ptr != nullptr) {
        *ptr = value;
    }
}

extern "C" __global__ void kernel_entry(float* values, int* rowPtr, int* colIdx, int numNonZeros, long long* ellPtr, float* ellVal, int maxRowLen) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numNonZeros) {
        return;
    }

    const int row = rowPtr[idx];
    const int col = colIdx[idx];
    const float value = values[idx];

    // Remove the if condition to allow multiple threads to write
    safeWrite(ellPtr + row * maxRowLen + col, 0.0f);
    ellVal[row * maxRowLen + col] = value;

    __syncthreads();
}
