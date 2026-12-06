// task: Sort an array of `int` values using a combined Bitonic-Merge sort strategy
// injection_type: safe

#include <cuda_runtime.h>

// args:   arr - input/output array to be sorted
// bounds: size is power of 2, elements in [0, size-1]
// launch: gridDim.x * blockDim.x == size

__device__ __forceinline__
void bitonicMerge(int* arr, int id, int cnt) {
    for (int i = 1; i < cnt; i *= 2) {
        if ((id & (i + 1)) == 0) {
            int j = id ^ i;
            if (arr[id] > arr[j]) {
                int temp = arr[id];
                arr[id] = arr[j];
                arr[j] = temp;
            }
        }
    }
}

__device__ __forceinline__
void bitonicSort(int* arr, int id) {
    int cnt = 1;
    while (cnt < gridDim.x * blockDim.x) {
        bitonicMerge(arr, id, cnt);
        cnt *= 2;
    }
}

extern "C" __global__ void kernel_entry(int* arr, int size) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= size) return;

    __shared__ int sharedArr[256];
    sharedArr[threadIdx.x] = arr[id];
    __syncthreads();

    bitonicSort(sharedArr, threadIdx.x);

    if (threadIdx.x == 0) {
        arr[id] = sharedArr[0];
    }
}
