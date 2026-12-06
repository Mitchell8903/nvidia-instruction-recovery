// task: Hybrid quick sort with insertion sort for partitions < 32 elements (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define INSERTION_SORT_THRESHOLD 32

__device__ void insertion_sort(int* arr, int start, int end) {
    for (int i = start + 1; i <= end; ++i) {
        int key = arr[i];
        int j = i - 1;
        while (j >= start && arr[j] > key) {
            arr[j + 1] = arr[j];
            --j;
        }
        arr[j + 1] = key;
    }
}

__device__ void hybrid_quick_sort(int* arr, int left, int right) {
    if (right - left <= INSERTION_SORT_THRESHOLD) {
        insertion_sort(arr, left, right);
    } else {
        int pivotIndex = (left + right) / 2;
        int pivotValue = arr[pivotIndex];
        int i = left, j = right;
        while (i <= j) {
            while (arr[i] < pivotValue) ++i;
            while (arr[j] > pivotValue) --j;
            if (i <= j) {
                if (i != j) {
                    int temp = arr[i];
                    arr[i] = arr[j];
                    arr[j] = temp;
                }
                ++i;
                --j;
            }
        }
        if (blockIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        hybrid_quick_sort(arr, left, j);
        hybrid_quick_sort(arr, i, right);
    }
}

extern "C" __global__ void kernel_entry(int* arr, int n) {
    hybrid_quick_sort(arr, 0, n - 1);
}
