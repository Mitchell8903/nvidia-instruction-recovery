// task: Sort `float` array using a warp-level insertion sort for block-local sorting
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void swap(float *a, float *b) {
    float t = *a;
    *a = *b;
    *b = t;
}

extern "C" __global__ void kernel_entry(float *array, int n) {
    // args:   array - input/output array of floats
    // bounds: 0 <= i < n for all accesses
    // launch: n is a multiple of blockDim.x

    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= n) return;

    float temp = array[gid];
    int j = tid - 1;

    while (j >= 0 && temp < array[j]) {
        array[j + 1] = array[j]; // Race here
        __syncthreads();
        j--;
    }

    array[j + 1] = temp;
}
