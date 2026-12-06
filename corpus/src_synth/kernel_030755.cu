// task: Subtracting synthesis filter bank update for timbre shaping (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   filterBank: input filter bank data (input/output), size: number of filters, blockSize: block size
// bounds: 0 <= i < size
// launch: gridDim.x * blockDim.x >= size

__device__ float clamp(float value) {
    return fminf(fmaxf(value, 0.0f), 1.0f);
}

extern "C" __global__ void kernel_entry(float* filterBank, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size) {
        // Example update: subtract a constant value from each filter coefficient
        float updateValue = 0.1f;
        filterBank[i] -= updateValue; // Removed __syncthreads()

        // Clamp the result to [0, 1]
        filterBank[i] = clamp(filterBank[i]);
    }
}
