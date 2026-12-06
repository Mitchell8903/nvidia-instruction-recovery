// task: Descramble `int` extracted watermark using a key-derived inverse permutation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input watermarked data (int*), size of data (int), decryption key (int)
// bounds: inputData must be accessible with indices [0, dataSize-1], key is a valid permutation
// launch: gridSize = ceil(dataSize / blockDim.x), blockSize = any positive integer

__device__ int inversePermute(int value, const int* permuteKey, int size) {
    for (int i = 0; i < size; ++i) {
        if (permuteKey[i] == value) {
            return i;
        }
    }
    return -1; // Invalid permutation key
}

extern "C" __global__ void kernel_entry(int* inputData, int dataSize, const int* permuteKey) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(dataSize)) {
        return;
    }

    int value = inputData[index];
    __syncthreads(); // Remove this barrier
    int decryptedValue = inversePermute(value, permuteKey, dataSize);
    inputData[index] = decryptedValue;
}
