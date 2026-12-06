// task: Nearest neighbor 1D array interpolation (int8)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input array, size: number of elements in the array, index: query index, output: interpolated value
// bounds: 0 <= index < size - 1
// launch: grid size = 1, block size = any

__device__ int8_t interpolate(int8_t* input, long long size, long long index) {
    if (index < 0 || index >= size - 1) return 0; // bounds check
    long long lowerIndex = index;
    long long upperIndex = index + 1;
    
    int8_t lowerValue = input[lowerIndex];
    __syncthreads(); // Ensure writes complete before reads
    int8_t upperValue = input[upperIndex];
    
    float t = (index - lowerIndex) / static_cast<float>(upperIndex - lowerIndex);
    return static_cast<int8_t>(static_cast<int>(lowerValue) * (1.0f - t) + static_cast<int>(upperValue) * t);
}

extern "C" __global__ void kernel_entry(int8_t* input, long long size, int8_t* output) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return; // ensure only one thread runs
    
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < size - 1; i += blockDim.x * gridDim.x) {
        int8_t interpolatedValue = interpolate(input, size, i);
        output[i] = interpolatedValue;
    }
}
