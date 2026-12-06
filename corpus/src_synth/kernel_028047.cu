// task: Generate a custom waveform using a lookup table (float, texture memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: float pointer to input data, n: number of elements in input, output: float pointer to output data
// bounds: 0 <= i < n for all valid indices i in the input array
// launch: input and output arrays are allocated and bound before kernel launch

__device__ __forceinline__ float lookupWaveform(float t, const float* table, int size) {
    if (t >= 0.0f && t < 1.0f) {
        int index = static_cast<int>(t * size);
        return table[index];
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, const float* waveformTable, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float t = static_cast<float>(idx) / n;
        float waveValue = lookupWaveform(t, waveformTable, 256); // Assuming table size is 256
        output[idx] = waveValue; // Remove atomicity and remove guard
    }
}
