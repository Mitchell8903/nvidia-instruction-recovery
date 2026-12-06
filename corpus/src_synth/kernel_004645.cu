// task: Sort `int` array where elements are gathered from global memory (sparse sort)
// injection_type: safe

#include <cuda_runtime.h>

// args:   int* d_input: input array to be sorted, char* d_mask: mask indicating valid elements, int n: number of elements in the array
// bounds: n > 0, d_input and d_mask are properly allocated and accessible on the device
// launch: grid stride loop, each thread sorts one element

__device__ __forceinline__ void bubbleSort(int* arr, char* mask, int idx) {
    for (int i = idx; i >= 1; --i) {
        if (mask[i] && mask[i-1]) {
            if (arr[i] < arr[i-1]) {
                int temp = arr[i];
                arr[i] = arr[i-1];
                arr[i-1] = temp;
            }
        }
    }
}

extern "C" __global__ void kernel_entry(int* d_input, char* d_mask, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        bubbleSort(d_input, d_mask, idx);
    }
}
