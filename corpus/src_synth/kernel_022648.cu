// task: Initialize gBest fitness (half) to `HALF_MAX`.
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define HALF_MAX 32767

extern "C" __global__ void kernel_entry(char* gBestFitness, int numElements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements) return;

    gBestFitness[idx] = (char)HALF_MAX; // Removed __syncthreads()
}
