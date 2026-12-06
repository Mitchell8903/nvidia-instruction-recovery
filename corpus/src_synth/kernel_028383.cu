// task: Batched computation of Delta coefficients for 13 float MFCCs, outputting int8
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: pointer to batched MFCC data (float)
// bounds: input_data is aligned on 256 bytes and contains at least batchSize * numMFCCs floats
// launch: gridDim.x * blockDim.x should be greater than or equal to batchSize

__device__ float calculateDelta(float a, float b, float c) {
    return (a - 2*b + c);
}

extern "C" __global__ void kernel_entry(float* input_data, int8_t* output_data, int batchSize, int numMFCCs) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batchSize) return;

    for (int i = 1; i < numMFCCs - 1; ++i) {
        float a = input_data[idx * numMFCCs + i - 1];
        float b = input_data[idx * numMFCCs + i];
        float c = input_data[idx * numMFCCs + i + 1];
        float delta = calculateDelta(a, b, c);
        output_data[idx * (numMFCCs - 2) + i - 1] = static_cast<int8_t>(delta * 127.0f); // Scale to int8 range
    }
}
