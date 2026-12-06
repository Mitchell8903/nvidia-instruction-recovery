// task: Sort `float` array with block-level insertion sort for small partitions
// injection_type: safe

#include <cuda_runtime.h>

// args:   arr: array to sort, n: number of elements in the array
// bounds: 0 <= n <= 1024 * blockDim.x * gridDim.x
// launch: gridDim.x * blockDim.x must be at least ceil(n / 32.0)

extern "C" __global__ void kernel_entry(float* arr, int n) {
    __shared__ float s_arr[32];

    int tid = threadIdx.x;
    int id = blockIdx.x * blockDim.x + tid;

    if (id < n) {
        s_arr[tid] = arr[id];
        __syncthreads();

        for (int i = 1; i <= tid; ++i) {
            float key = s_arr[tid];
            int j = i - 1;
            while (j >= 0 && s_arr[j] > key) {
                s_arr[j + 1] = s_arr[j];
                --j;
            }
            s_arr[j + 1] = key;
        }

        __syncthreads();
    }

    if (id < n) {
        arr[id] = s_arr[tid];
    }
}
