// task: Bitonic sort on small arrays in shared memory (int).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void bitonicMerge(int* arr, int lo, int cnt, int dir) {
    for (int stride = cnt; stride > 0; stride >>= 1) {
        __syncthreads();
        for (int j = lo + stride - 1; j < lo + cnt; j += stride * 2) {
            if ((j & stride) == 0 && ((arr[j] > arr[j + stride]) == dir)) {
                int temp = arr[j];
                arr[j] = arr[j + stride]; // WAW race here
                arr[j + stride] = temp;
            }
        }
    }
}

__device__ void bitonicSort(int* arr, int lo, int cnt) {
    if (cnt < 2)
        return;
    __syncthreads();
    for (int sz = 1; sz <= cnt; sz <<= 1) {
        bitonicMerge(arr, lo, sz, 0);
        bitonicMerge(arr, lo + sz / 2, sz, 1);
    }
}

extern "C" __global__ void kernel_entry(int* arr, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    __shared__ int sdata[512];
    sdata[threadIdx.x] = arr[idx];

    bitonicSort(sdata, 0, blockDim.x);
    if (threadIdx.x < blockDim.x / 2) {
        arr[idx] = sdata[threadIdx.x];
    }
}
