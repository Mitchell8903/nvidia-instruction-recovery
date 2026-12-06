// task: Search `int` array for a specific pattern of 0s and 1s in its binary representation
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ bool matchPattern(int value, int pattern, int patternLen) {
    for (int i = 0; i < patternLen; ++i) {
        if (((value >> i) & 1) != ((pattern >> i) & 1)) {
            return false;
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(int* inputArray, int length, int pattern, int patternLen, bool* result) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(length)) {
        if (matchPattern(inputArray[index], pattern, patternLen)) {
            result[index] = true;  // Removed __syncthreads()
        } else {
            result[index] = false;
        }
    }
}
