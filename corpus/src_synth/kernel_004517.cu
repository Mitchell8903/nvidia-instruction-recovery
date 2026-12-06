// task: Selection sort integers (per thread block, shared memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   arr - input/output array of integers, n - size of array
// bounds: n > 0
// launch: grid-stride loop with one block; threads perform selection sort on their segment

__device__ void swap(int& a, int& b) {
    int temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(int* arr, int n) {
    __shared__ int sarr[256]; // Shared memory for block
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < n) {
        sarr[tid] = arr[gid];
    }

    for (int i = tid; i < 256 && i < n; i += blockDim.x) {
        int min_idx = i;
        for (int j = i + blockDim.x; j < 256 && j < n; j += blockDim.x) {
            if (sarr[j] < sarr[min_idx]) {
                min_idx = j;
            }
        }
        swap(sarr[i], sarr[min_idx]);
    }

    if (gid < n) {
        arr[gid] = sarr[tid];
    }
}
