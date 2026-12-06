// task: Sort `int` array with a block-level Quick sort implementation (recursive calls simulated)
// injection_type: oob_write

#include <cuda_runtime.h>

#define BLOCK_SIZE 256

__device__ void swap(int* a, int* b) {
    int t = *a;
    *a = *b;
    *b = t;
}

__device__ int partition(int* arr, int low, int high) {
    int pivot = arr[high];
    int i = (low - 1);
    for (int j = low; j <= high - 1; ++j) {
        if (arr[j] < pivot) {
            ++i;
            swap(&arr[i], &arr[j]);
        }
    }
    swap(&arr[i + 1], &arr[high]);
    return (i + 1);
}

__device__ void quickSort(int* arr, int low, int high) {
    if (low < high) {
        int pi = partition(arr, low, high);
        quickSort(arr, low, pi - 1);
        quickSort(arr, pi + 1, high);
    }
}

extern "C" __global__ void kernel_entry(int* arr, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsize = blockDim.x;

    // Each thread sorts a segment of the array
    for (int i = tid; i < n; i += bsize) {
        __shared__ int shared_arr[BLOCK_SIZE];
        shared_arr[tid] = arr[i];
        __syncthreads();

        // Sort within the block
        quickSort(shared_arr, 0, BLOCK_SIZE - 1);
        __syncthreads();

        // Write back to global memory
        if (i <= n) {  // Vulnerability: changed '<' to '<='
            arr[i] = shared_arr[tid];
        }
    }
}
