// task: Sort `int` array using a warp-level Bitonic sort for 64 elements (via two warps)
// injection_type: safe

#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ void bitonicMerge(int* arr, int lo, int hi, bool up) {
    while (hi - lo > 1) {
        int i = lo;
        int stride = (hi - lo) / 2;
        for (; i < lo + stride; ++i) {
            if ((arr[i] ^ arr[i + stride]) & (up ? 0 : 0x80000000)) {
                int temp = arr[i];
                arr[i] = arr[i + stride];
                arr[i + stride] = temp;
            }
        }
        __syncthreads();
        hi -= stride;
    }
}

__device__ void bitonicSort(int* arr, int lo, int hi) {
    if (hi - lo <= WARP_SIZE) {
        for (int step = 2; step <= hi - lo; step <<= 1) {
            for (int i = lo; i < lo + hi - lo; i += step) {
                bitonicMerge(arr, i, min(i + step, lo + hi), true);
                __syncthreads();
                bitonicMerge(arr, i, min(i + step, lo + hi), false);
                __syncthreads();
            }
        }
    } else {
        int mid = (lo + hi) / 2;
        bitonicSort(arr, lo, mid);
        __syncthreads();
        bitonicSort(arr, mid, hi);
        __syncthreads();
        bitonicMerge(arr, lo, hi, true);
        __syncthreads();
    }
}

extern "C" __global__ void kernel_entry(int* arr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 64) {
        bitonicSort(arr, idx, idx + 1);
    }
}
