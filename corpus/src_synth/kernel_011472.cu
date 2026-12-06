// task: Segmented count of elements greater than a threshold in float array
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inputArray - float array, threshold - float, outputCount - int*
// bounds: inputArray size is a positive integer, threshold is a valid float, outputCount points to allocated memory
// launch: grid-stride loop with 1D blocks and at least one block

__device__ __forceinline__ bool greaterThanThreshold(float value, float threshold) {
    return value > threshold;
}

extern "C" __global__ void kernel_entry(const float* inputArray, int arraySize, float threshold, int* outputCount) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (globalIdx >= arraySize) {
        return;
    }

    bool result = greaterThanThreshold(inputArray[globalIdx], threshold);

    __shared__ int sharedCount[256];
    sharedCount[threadIdx.x] = result ? 1 : 0;

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sharedCount[threadIdx.x] += sharedCount[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Out-of-bounds write
    outputCount[blockIdx.x + 1] = sharedCount[0]; // Change this line to introduce the vulnerability
}
