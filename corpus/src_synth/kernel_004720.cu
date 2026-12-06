// task: Sort `int` array using a block-level sample sort
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr - input array to sort, n - number of elements in arr
// bounds: n must be a multiple of blockDim.x * gridDim.x
// launch: (n + blockDim.x - 1) / blockDim.x blocks per multiprocessor

__device__ int sample_sort_partition(int* arr, int n, int pivot) {
    int i = threadIdx.x;
    if (i < n) {
        if (arr[i] < pivot) {
            arr[i] = __int2float_rn(arr[i]); // Plain non-atomic write instead of atomicAdd
        } else {
            arr[i] = -__int2float_rn(arr[i]);
        }
    }
    __syncthreads();

    int j = 0;
    for (int k = i; k < n; k += blockDim.x) {
        if (arr[k] > 0) {
            int tmp = arr[j];
            arr[j++] = arr[k];
            arr[k] = tmp;
        }
    }
    __syncthreads();

    return j;
}

extern "C" __global__ void kernel_entry(int* arr, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int pivot = arr[idx];
        int k = sample_sort_partition(arr, n, pivot);
        // Removed the guard to serialize writes
        int tmp = arr[k];
        arr[k] = arr[idx]; // Plain non-atomic write instead of atomicExch
        arr[idx] = tmp;
    }
}
