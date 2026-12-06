// task: Sort `int` array where elements are indices into another array (indirect stable sort)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   values - int array containing values to be sorted, n - size of arrays
// bounds: n > 0, values[0..n-1] are valid indices into another array
// launch: any grid/block size; assumes each thread sorts one element

__device__ void bubbleSort(int *values, int *indices, int start, int end) {
    for (int i = start; i < end - 1; ++i) {
        for (int j = start; j < end - i - 1; ++j) {
            if (values[j] > values[j + 1]) {
                // Swap indices
                int temp = indices[j];
                indices[j] = indices[j + 1];
                indices[j + 1] = temp;
                __syncthreads(); // Remove this barrier to introduce WAR race
                // Swap values
                temp = values[j];
                values[j] = values[j + 1];
                values[j + 1] = temp;
            }
        }
    }
}

extern "C" __global__ void kernel_entry(int *values, int *indices, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < n) {
        bubbleSort(values, indices, tid, tid + 1);
    }
}
