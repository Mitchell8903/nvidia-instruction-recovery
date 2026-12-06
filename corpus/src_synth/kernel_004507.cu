// task: Quick sort key-value pairs (int key, int value, in-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void swap(int* a, int* b) {
    int temp = *a;
    *a = *b;
    *b = temp;
}

__device__ int partition(int* keys, int* values, int low, int high) {
    int pivot = keys[high];
    int i = (low - 1);
    for (int j = low; j <= high - 1; ++j) {
        if (keys[j] < pivot) {
            i++;
            swap(&keys[i], &keys[j]);
            // Missing __syncthreads() here
            swap(&values[i], &values[j]);
        }
    }
    swap(&keys[i + 1], &keys[high]);
    swap(&values[i + 1], &values[high]);
    return (i + 1);
}

__device__ void quickSort(int* keys, int* values, int low, int high) {
    if (low < high) {
        int pi = partition(keys, values, low, high);
        quickSort(keys, values, low, pi - 1);
        quickSort(keys, values, pi + 1, high);
    }
}

extern "C" __global__ void kernel_entry(int* keys, int* values, int n) {
    if (blockIdx.x * blockDim.x + threadIdx.x < n) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        quickSort(keys, values, idx, idx);
    }
}
