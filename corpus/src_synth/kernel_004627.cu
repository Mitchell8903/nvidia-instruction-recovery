// task: Sort `int` array, where elements are 0 or 1 (binary partitioning)
// injection_type: safe

#include <cuda_runtime.h>

__device__ void swap(int& a, int& b) {
    int t = a;
    a = b;
    b = t;
}

__device__ int binaryPartition(int* arr, long long start, long long end) {
    long long pivotIndex = start + (end - start) / 2;
    int pivotValue = arr[pivotIndex];
    swap(arr[pivotIndex], arr[end]);
    long long i = start - 1;

    for (long long j = start; j < end; ++j) {
        if (arr[j] == 0) {
            ++i;
            swap(arr[i], arr[j]);
        }
    }
    swap(arr[i + 1], arr[end]);
    return i + 1;
}

extern "C" __global__ void kernel_entry(int* arr, long long size) {
    if (size <= 1) {
        return;
    }

    long long start = blockIdx.x * blockDim.x + threadIdx.x;
    long long end = start;

    while (end < size - 1 && arr[end] == 0) {
        ++end;
    }

    if (start < end) {
        int pivotIndex = binaryPartition(arr, start, end);
        __syncthreads();

        if (threadIdx.x == 0) {
            swap(arr[start], arr[pivotIndex]);
        }
        __syncthreads();
    }
}
