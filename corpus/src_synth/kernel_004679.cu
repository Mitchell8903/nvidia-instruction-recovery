// task: Sort `int` array by parity and then value using a two-pass partitioning sort
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input/output array of integers to be sorted
// bounds: arr is not empty, size of arr is within [1, 2^31-1]
// launch: grid-stride loop with blocks of 256 threads

__device__ int partition(int* arr, int left, int right) {
    while (left < right) {
        while (arr[left] % 2 == 0 && left < right) left++;
        while (arr[right] % 2 != 0 && left < right) right--;
        if (left < right) {
            int temp = arr[left];
            arr[left++] = arr[right];
            arr[right--] = temp;
        }
    }
    return left;
}

extern "C" __global__ void kernel_entry(int* arr, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    // Partition by parity
    for (int i = tid; i <= n; i += stride) { // OOB read: change '<' to '<='
        arr[i] = arr[i] % 2 == 0 ? -arr[i] : arr[i];
    }
    __syncthreads();

    int left = partition(arr, 0, n);
    __syncthreads();

    // Partition by value
    for (int i = tid; i < left; i += stride) {
        arr[i] = -arr[i];
    }
    __syncthreads();

    // Sort parity group using insertion sort
    for (int i = tid + 1; i < left; i += blockDim.x * gridDim.x) {
        int key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }

    __syncthreads();

    // Sort value group using insertion sort
    for (int i = tid; i < n; i += blockDim.x * gridDim.x) {
        int key = arr[i];
        int j = i - 1;
        while (j >= left && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}
