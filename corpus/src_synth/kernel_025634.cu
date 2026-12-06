// task: Reverse a list of class labels (int)
// injection_type: safe

#include <cuda_runtime.h>

__device__ void reverseArray(int* arr, int n) {
    for (int i = 0; i < n / 2; ++i) {
        int temp = arr[i];
        arr[i] = arr[n - i - 1];
        arr[n - i - 1] = temp;
    }
}

extern "C" __global__ void kernel_entry(int* labels, int size) {
    // Ensure bounds are respected
    if (blockIdx.x * blockDim.x + threadIdx.x < size) {
        int index = blockIdx.x * blockDim.x + threadIdx.x;
        reverseArray(labels, size);
    }
}
