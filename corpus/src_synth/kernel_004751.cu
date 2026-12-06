// task: Sort `float` array using a single-pass, in-place, block-local Bitonic Sort (N=256)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input/output array, n - size of the array
// bounds: 0 <= n <= 256, n is a power of 2
// launch: gridDim.x * blockDim.x == 256

__device__ void bitonicMerge(float* arr, int low, int cnt, int dir) {
    for (int i = 0; i < cnt / 2; ++i) {
        int idx1 = low + 2 * i;
        int idx2 = low + cnt - 1 - 2 * i;
        if ((arr[idx1] > arr[idx2]) == dir) { // Change to allow out-of-bounds access
            float temp = arr[idx1];
            arr[idx1] = arr[idx2];
            arr[idx2] = temp;
        }
    }
}

__device__ void bitonicSort(float* arr, int low, int cnt) {
    if (cnt <= 1) return;
    bitonicSort(arr, low, cnt / 2);
    bitonicSort(arr, low + cnt / 2, cnt / 2);
    bitonicMerge(arr, low, cnt, 0);
}

extern "C" __global__ void kernel_entry(float* arr, int n) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    if (idx < n) {
        shared[tid] = arr[idx];
        __syncthreads();
    }

    bitonicSort(shared, 0, blockDim.x); // Change to allow out-of-bounds access
    __syncthreads();

    if (idx < n) {
        arr[idx] = shared[tid];
    }
}
