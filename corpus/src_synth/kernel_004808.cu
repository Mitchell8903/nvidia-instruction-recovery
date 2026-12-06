// task: Linear search `int` array for first occurrence using shared memory cache for block-local segment
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A(int*): input array to search, x(int): value to find, result(int*): output variable for index or -1 if not found
// bounds: A is at least n elements long, n > 0
// launch: grid-stride loop over blocks with at least one thread per block

__device__ int linearSearchShared(int* A, int x) {
    __shared__ int sharedA[256]; // Adjust size as needed for cache line alignment and block size
    int tid = threadIdx.x;
    int n = blockDim.x * blockIdx.x + threadIdx.x;

    if (tid < 256 && n < gridDim.x * blockDim.x) { // Ensure within bounds
        sharedA[tid] = A[n];
    }
    __syncthreads();

    int result = -1;
    for (int i = tid; i < 256; i += blockDim.x) {
        if (sharedA[i] == x && result == -1) {
            result = n + i;
            break;
        }
    }

    return result;
}

extern "C" __global__ void kernel_entry(int* A, int x, int* result) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) { // Ensure within bounds
        *result = linearSearchShared(A, x);
    }
}
