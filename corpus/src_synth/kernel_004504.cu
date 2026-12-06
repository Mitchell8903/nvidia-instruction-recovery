// task: Quick sort partitioning step (Lomuto, int array, in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ int partition(int* arr, int low, int high) {
    int pivot = arr[high];
    int i = low - 1;
    for (int j = low; j <= high - 1; ++j) {
        if (arr[j] < pivot) {
            ++i;
            int temp = arr[i];
            arr[i] = arr[j];
            arr[j] = temp;
        }
    }
    int temp = arr[i + 1];
    arr[i + 1] = arr[high];
    arr[high] = temp;
    return i + 1;
}

extern "C" __global__ void kernel_entry(int* arr, int low, int high) {
    if (blockIdx.x * blockDim.x + threadIdx.x < high - low + 1) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x + low;
        int partitionIndex = partition(arr, low, high);
        if (idx == partitionIndex) {
            __syncthreads();
            return;
        }
        if (idx < partitionIndex) {
            int temp = arr[idx];
            arr[idx] = arr[partitionIndex];
            arr[partitionIndex] = temp;
        } else {
            __syncthreads(); // Divergent barrier
        }
    }
}
