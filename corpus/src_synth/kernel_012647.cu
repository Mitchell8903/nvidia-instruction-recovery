// task: Compute sparse histogram of non-zero values (CSR, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* values, int* rowPtr, int* colIdx, int* histogram, int numElements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements) return;

    float value = values[idx];
    atomicAdd(&histogram[(int)value], 1); // Removed synchronization barrier
}
