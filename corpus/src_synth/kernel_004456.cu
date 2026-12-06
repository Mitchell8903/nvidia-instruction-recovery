// task: Bitonic sort with explicit __syncthreads for block synchronization
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to array of floats, size: number of elements in the array
// bounds: size must be a power of 2
// launch: gridDim.x * blockDim.x = size

__device__ void bitonicMerge(float* input, int size) {
    for (int s = 2; s <= size; s *= 2) {
        for (int i = 0; i < size; i += s) {
            int p = s / 2;
            for (int j = i; j < i + p; ++j) {
                if ((j & (p - 1)) == 0) {
                    float a = input[j];
                    float b = input[j + p];
                    __syncthreads();
                    if (a > b) {
                        input[j] = b;
                        // WAW race: removed the atomicAdd and replaced with a plain non-atomic write
                        input[j + p] = a; 
                    }
                }
            }
        }
    }
}

extern "C" __global__ void kernel_entry(float* input, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        bitonicMerge(input, size);
    }
}
