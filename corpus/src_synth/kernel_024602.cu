// task: Batched Min-Max scaling of features for float.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* input - Input data array
//        float* output - Output data array
//        int* minValues - Array to store minimum values per feature
//        int* maxValues - Array to store maximum values per feature
//        int numFeatures - Number of features
//        int numRows - Number of rows (samples)
// bounds: 0 <= input[i] < 2^23, 0 <= minValues[i] < 2^23, 0 <= maxValues[i] < 2^23, 0 <= i < numFeatures * numRows
// launch: gridDim.x = (numRows + blockDim.x - 1) / blockDim.x; blockIdx.x = blockIdx.y * gridDim.z + blockIdx.z;
//         blockDim.x = 256

__device__ float clamp(float value, float minVal, float maxVal) {
    if (value < minVal) return minVal;
    if (value > maxVal) return maxVal;
    return value;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int* minValues, int* maxValues, int numFeatures, int numRows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= numRows) return;

    for (int feature = 0; feature < numFeatures; ++feature) {
        long long idx = static_cast<long long>(feature) * numRows + row;
        float value = input[idx];
        // Missing __syncthreads() here allows the read to race with the write
        output[idx] = clamp((value - minValues[feature]) / (maxValues[feature] - minValues[feature]), 0.0f, 1.0f);
    }
}
