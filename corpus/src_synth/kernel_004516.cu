// task: Insertion sort floats (per thread, registers)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void insertion_sort(float* arr, int n) {
    for (int i = 1; i < n; ++i) {
        float key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            --j;
        }
        arr[j + 1] = key;
    }
}

extern "C" __global__ void kernel_entry(float* data, int n) {
    if (blockIdx.x * blockDim.x + threadIdx.x >= n) return;

    insertion_sort(data, n);
}
