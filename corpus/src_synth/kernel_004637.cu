// task: Sort `int` array with a multi-block Bitonic sort (N=8192)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ int bitonicMerge(int arr[], int low, int cnt, int dir) {
    for (int i = low; i < low + cnt / 2; ++i) {
        if ((dir == 1 && arr[i] > arr[i + cnt / 2]) ||
            (dir == 0 && arr[i] < arr[i + cnt / 2])) {
            int temp = arr[i];
            arr[i] = arr[i + cnt / 2];
            arr[i + cnt / 2] = temp;
        }
    }
    return cnt;
}

__device__ void bitonicSort(int arr[], int low, int n, int dir) {
    if (n <= 1)
        return;
    int m = n / 2;
    bitonicSort(arr, low, m, 1);
    bitonicSort(arr, low + m, m, 0);
    bitonicMerge(arr, low, n, dir);
}

extern "C" __global__ void kernel_entry(int arr[], int N) {
    extern __shared__ int shared_arr[];
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int global_idx = bid * blockDim.x + tid;

    if (global_idx < N) {
        shared_arr[tid] = arr[global_idx];
        __syncthreads();
    }

    bitonicSort(shared_arr, 0, blockDim.x, 1);
    __syncthreads();

    for (int s = blockDim.x; s < N; s *= 2) {
        if ((tid & (s - 1)) == 0) {
            int partner_idx = tid + s;
            if (partner_idx < N) {
                bitonicMerge(shared_arr, tid, s, tid % s != 0); // Divergent barrier
                __syncthreads();
            }
        }
    }

    if (global_idx < N) {
        arr[global_idx] = shared_arr[tid];
    }
}
