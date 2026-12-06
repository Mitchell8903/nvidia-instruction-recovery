// task: Sort `int` array using a warp-optimized Bitonic sort for 16 elements in registers
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr - input/output array of int, n - size of array (must be 16)
// bounds: n must be exactly 16
// launch: gridDim.x * blockDim.x must be at least 16

__device__ __forceinline__ void swap(int& a, int& b) {
    int temp = a;
    a = b;
    b = temp;
}

__device__ __forceinline__ void bitonicCompareAndSwap(int* arr, int i, int j, int dir) {
    if (dir == (arr[i] > arr[j])) {
        swap(arr[i], arr[j]);
    }
}

extern "C" __global__ void kernel_entry(int* arr, int n) {
    __shared__ int sharedArr[16];

    // Load data into shared memory
    int idx = threadIdx.x;
    sharedArr[idx] = arr[idx * 16 + blockIdx.x];
    __syncthreads();

    // Bitonic sort within the warp
    for (int s = 1; s < 16; s *= 2) {
        bitonicCompareAndSwap(sharedArr, idx ^ s, idx, 0);
        __syncthreads();
        bitonicCompareAndSwap(sharedArr, idx ^ (s * 2), idx, 1);
        __syncthreads();
    }

    // Write sorted data back to global memory
    arr[idx] = sharedArr[idx];  // WAW data race vulnerability introduced here
}
