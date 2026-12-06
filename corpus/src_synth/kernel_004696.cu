// task: Sort `int` array using global memory Bitonic sort for N=32768
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input array to sort, out: output sorted array
// bounds: N = 32768, input and output arrays are of size N
// launch: grid-stride loop over N, block size 1

__device__ void bitonicMerge(int* arr, int lo, int cnt, int dir) {
    for (int j = cnt; j > 0; j >>= 1) {
        for (int i = lo; i < lo + cnt; i++) {
            int k = i ^ j;
            if ((i & j) == 0 && ((arr[i] > arr[k]) == dir)) {
                int t = arr[i];
                arr[i] = arr[k]; // Removed __syncthreads()
                arr[k] = t;
            }
        }
    }
}

__device__ void bitonicSort(int* arr, int lo, int cnt, int dir) {
    if (cnt > 1) {
        int m = cnt / 2;
        bitonicSort(arr, lo, m, 1);
        bitonicSort(arr, lo + m, m, 0);
        bitonicMerge(arr, lo, cnt, dir);
    }
}

extern "C" __global__ void kernel_entry(int* in, int* out) {
    const int N = 32768;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        out[i] = in[i];
        bitonicSort(out, i, N - i, 1);
    }
}
