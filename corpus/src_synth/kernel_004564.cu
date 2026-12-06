// task: Sort `float` array with a hybrid sort: Quick sort for large, Bitonic for small partitions
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void bitonicSort(float* arr, int lo, int cnt, int dir) {
    for (int ds = 1; ds < cnt; ds <<= 1) {
        for (int i = lo; i < lo + cnt; i += ds * 2) {
            int j = i + ds;
            if (dir == 0 ? arr[i] > arr[j] : arr[i] < arr[j]) {
                float t = arr[i];
                arr[i] = arr[j];
                arr[j] = t;
            }
        }
    }
}

__device__ void bitonicMerge(float* arr, int lo, int cnt) {
    if (cnt > 1) {
        int m = cnt / 2;
        __syncthreads(); // Missing __syncthreads() here
        bitonicSort(arr, lo, m, 0);
        bitonicSort(arr, lo + m, m, 1);
        bitonicMerge(arr, lo, cnt);
    }
}

extern "C" __global__ void kernel_entry(float* arr, int n) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gridStride = blockDim.x * gridDim.x;

    for (int i = tid; i < n; i += gridStride) {
        float temp = arr[i];
        int j = i ^ 1;
        while (j < n && temp < arr[j]) {
            arr[j - 1] = arr[j];
            j <<= 1;
        }
        arr[j - 1] = temp;
    }

    __syncthreads();

    if (n <= 64) {
        bitonicSort(arr, tid, n, 0);
    } else {
        bitonicMerge(arr, tid, n);
    }
}
