// task: Apply a Savitzky-Golay filter to peptide retention time profiles (float, batched)
// injection_type: waw_data_race

// args:   float *input - input data (batched), float *output - output data (same size)
// bounds: input/output must be of equal size, non-empty
// launch: any positive grid/block sizes

#include <cuda_runtime.h>

__device__ float savitzkyGolayFilter(float *data, int startIndex, int endIndex, int windowSize, float *coefficients) {
    if (startIndex < 0 || endIndex >= windowSize || startIndex > endIndex) {
        return data[startIndex];
    }

    float result = 0.0f;
    for (int i = 0; i < windowSize; ++i) {
        result += coefficients[i] * data[startIndex + i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float *input, float *output, int batchSize, int profileLength, int windowSize, float *coefficients) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batchSize * profileLength) {
        return;
    }

    int batchIndex = idx / profileLength;
    int profileIndex = idx % profileLength;

    output[idx] = savitzkyGolayFilter(&input[batchIndex * profileLength], profileIndex, profileIndex + windowSize - 1, windowSize, coefficients); // WAW race: remove atomic
}
