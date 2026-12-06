// task: Top-K largest float key-int value pairs (quickselect variant)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   keys: input array of floats, values: input array of ints, outputKeys: output array of floats, outputValues: output array of ints, k: number of largest elements to find
// bounds: 0 <= keys[i] <= 1.0 for all i, k > 0, k <= size of keys/values arrays
// launch: grid-stride loop with block size of at least 256

extern "C" __global__ void kernel_entry(float* keys, int* values, float* outputKeys, int* outputValues, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k) return;

    __shared__ float sharedKeys[256];
    __shared__ int sharedValues[256];

    sharedKeys[threadIdx.x] = keys[idx];
    sharedValues[threadIdx.x] = values[idx];
    // Removed the syncthreads() here to introduce WAR data race
    // __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && sharedKeys[threadIdx.x] < sharedKeys[threadIdx.x + s]) {
            float tempKey = sharedKeys[threadIdx.x];
            int tempValue = sharedValues[threadIdx.x];
            sharedKeys[threadIdx.x] = sharedKeys[threadIdx.x + s];
            sharedValues[threadIdx.x] = sharedValues[threadIdx.x + s];
            sharedKeys[threadIdx.x + s] = tempKey;
            sharedValues[threadIdx.x + s] = tempValue;
        }
    }
    __syncthreads();

    outputKeys[idx] = sharedKeys[0];
    outputValues[idx] = sharedValues[0];
}
