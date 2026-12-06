// task: Binarize 8x8 float difference matrix based on the median of its column values for dHash
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input 8x8 float difference matrix, output: binarized output 8x8 char matrix
// bounds: input is always an 8x8 float matrix; no bounds checking needed for this fixed size
// launch: 1 block with 64 threads (1 thread per element)

__device__ float median(float arr[8]) {
    float sorted[8];
    for (int i = 0; i < 8; ++i) sorted[i] = arr[i];
    // Simple bubble sort for demonstration purposes
    for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 7 - i; ++j)
            if (sorted[j] > sorted[j + 1]) {
                float temp = sorted[j];
                sorted[j] = sorted[j + 1];
                sorted[j + 1] = temp;
            }
    return sorted[3]; // Median of 8 elements
}

extern "C" __global__ void kernel_entry(float* input, char* output) {
    int idx = threadIdx.x; // Thread index within block (0 to 63)
    
    float column[8];
    for (int i = 0; i < 8; ++i) {
        column[i] = input[idx + i * 8]; // Load column elements for this thread
    }
    
    __syncthreads(); // Ensure all columns are loaded before calculating median
    
    float med = median(column);
    
    for (int i = 0; i < 8; ++i) {
        output[i * 8 + idx] = input[i * 8 + idx] > med ? 1 : 0; // Binarize based on median
    }
}
