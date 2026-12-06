// task: Search `int` array for first zero element in a block-local segment
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to int array, N: size of the array
// bounds: 0 <= idx < N, N is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x threads, block size must divide N

__device__ void searchForZero(int* input, long long idx) {
    __shared__ int sharedData[256];
    
    // Load data into shared memory
    if (idx < 256) {
        sharedData[idx] = input[idx + blockIdx.x * blockDim.x];
    }
    __syncthreads();

    // Perform grid-stride loop to find the first zero in block-local segment
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (idx < stride && sharedData[idx] == 0) {
            sharedData[0] = idx + blockIdx.x * blockDim.x;
            __syncthreads();
            if (idx == 0) {
                input[blockIdx.x * blockDim.x] = sharedData[0];
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void kernel_entry(int* input, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Injected out-of-bounds write vulnerability
        searchForZero(input, idx);
    }
}
