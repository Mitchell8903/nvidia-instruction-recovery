// task: Restore 2D 8x8 block from 1D array with EOB markers (int, JPEG-like)
// injection_type: divergent_thread

// args:   int* inputArray, char* outputArray
// bounds: 0 <= x < 64, 0 <= y < 64
// launch: gridDim.x * blockDim.x == 64 and gridDim.y * blockDim.y == 64

#include <cuda_runtime.h>

__device__ __forceinline__ bool isEOB(int value) {
    return (value >> 7) & 1;
}

extern "C" __global__ void kernel_entry(int* inputArray, char* outputArray) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    const long long index = (long long)y * 64 + x;
    
    if (x >= 64 || y >= 64) return; // Bounds check

    int value = inputArray[index];
    char pixelValue = static_cast<char>(value & 0x7F);

    if (!isEOB(value)) {
        outputArray[index] = pixelValue;
    } else {
        const long long nextIndex = index + 1;

        if (nextIndex < 4096) { // Bounds check for next element
            int nextValue = inputArray[nextIndex];
            char nextPixelValue = static_cast<char>(nextValue & 0x7F);

            if (!isEOB(nextValue)) {
                outputArray[index] = pixelValue;
                outputArray[nextIndex] = nextPixelValue;
            } else {
                // Handle EOB marker without next data
                outputArray[index] = 0; // Set to default or handle as needed
            }
        } else {
            // Handle end of array
            outputArray[index] = pixelValue; // Set to default or handle as needed
        }
    }

    if (threadIdx.x < 32) { __syncthreads(); } // Divergent barrier
}
