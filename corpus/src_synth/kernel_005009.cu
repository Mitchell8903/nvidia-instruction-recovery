// task: Find first local minima in a 1D `int` array
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr - input int array
// bounds: arr is at least of size blockDim.x + 2 (bounds check not needed for global indices)
// launch: gridSize * blockSize <= 1024

__device__ int min_value(int a, int b) {
    return (a < b) ? a : b;
}

extern "C" __global__ void kernel_entry(int* arr, int* result) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x + 1;
    
    if (idx > gridDim.x * blockDim.x) {
        return;
    }
    
    if (arr[idx] <= min_value(arr[idx - 1], arr[idx + 1])) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        atomicMin(result, arr[idx]);
    }
}
