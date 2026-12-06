// task: Sort `int` array using a `std::sort` equivalent kernel for small sizes
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int partition(int* arr, long long low, long long high) {
    int pivot = arr[high];
    int i = (low - 1);
    for (long long j = low; j <= high - 1; j++) {
        if (arr[j] < pivot) {
            i++;
            int temp = arr[i];
            arr[i] = arr[j];
            arr[j] = temp;
        }
    }
    int temp = arr[i + 1];
    arr[i + 1] = arr[high];
    arr[high] = temp;
    return (i + 1);
}

__device__ void quickSort(int* arr, long long low, long long high) {
    if (low < high) {
        long long pi = partition(arr, low, high);
        quickSort(arr, low, pi - 1); // Removed atomicAdd to introduce WAW race
        quickSort(arr, pi + 1, high); // Removed atomicAdd to introduce WAW race
    }
}

extern "C" __global__ void kernel_entry(int* arr, int size) {
    if (blockIdx.x * blockDim.x + threadIdx.x < size) {
        quickSort(arr, blockIdx.x * blockDim.x + threadIdx.x, blockIdx.x * blockDim.x + threadIdx.x);
    }
}
