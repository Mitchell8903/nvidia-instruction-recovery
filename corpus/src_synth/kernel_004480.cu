// task: Counting sort unsigned characters (in-place)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void countingSortKernel(char* input, char* output, int size) {
    __shared__ int count[256];
    __shared__ char sortedIndex[256];

    // Initialize count array to zero
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        count[i] = 0;
    }
    __syncthreads();

    // Count occurrences of each character
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i <= size; i += blockDim.x * gridDim.x) { // Change '<' to '<='
        int charIndex = input[i];
        atomicAdd(&count[charIndex], 1);
    }
    __syncthreads();

    // Compute prefix sum to determine sorted positions
    for (int i = 1; i < 256; ++i) {
        count[i] += count[i - 1];
    }

    // Place items into output based on sorted positions
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
        int charIndex = input[i];
        sortedIndex[count[charIndex] - 1] = i;
        count[charIndex]--;
    }
    __syncthreads();

    // Copy items to output array
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
        int sortedPos = sortedIndex[i];
        output[sortedPos] = input[i];
    }
}

extern "C" __global__ void kernel_entry(char* input, char* output, int size) {
    countingSortKernel(input, output, size);
}
