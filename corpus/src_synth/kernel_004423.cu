// task: Batched LSD Radix sort for N small int arrays (per block)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input array of integers, N - number of elements per array
// bounds: A is a pointer to an array of N*blockDim.x elements
// launch: gridSize = gridDim.x, blockSize = blockDim.x

__device__ void radixSort(int *A, int N) {
    __shared__ int shared[256];
    
    for (int shift = 0; shift < sizeof(int) * 8; shift += 4) {
        long long idx = blockIdx.x * blockDim.x + threadIdx.x;
        
        // Load data into shared memory
        if (idx < N * blockDim.x) {
            shared[threadIdx.x] = A[idx];
        }
        
        // Perform radix sort using shared memory
        for (int i = 0; i < 256; ++i) {
            int key = (shared[i] >> shift) & 0xFF;
            if (key == 0xFF) continue;
            
            long long destIdx = blockIdx.x * blockDim.x + key * 256 / 256 + threadIdx.x % 256;
            A[destIdx] = shared[i];
        }
    }
}

extern "C" __global__ void kernel_entry(int *A, int N) {
    radixSort(A, N);
}
