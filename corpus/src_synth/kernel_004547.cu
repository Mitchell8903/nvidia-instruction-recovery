// task: Sort integers within contiguous blocks using shared memory Bitonic sort
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void bitonic_merge(int *data, int lo, int cnt) {
    for (int delta = cnt / 2; delta > 0; delta /= 2) {
        #pragma unroll
        for (int i = lo; i <= lo + cnt; i++) { // Shift read index by +1
            int j = i ^ delta;
            if (j > i) {
                __syncthreads();
                if ((i & delta) == 0 && data[i] > data[j]) {
                    int t = data[i];
                    data[i] = data[j];
                    data[j] = t;
                }
                __syncthreads();
            }
        }
    }
}

__device__ void bitonic_sort(int *data, int lo, int cnt) {
    if (cnt <= 1) return;
    bitonic_sort(data, lo, cnt / 2);
    bitonic_sort(data, lo + cnt / 2, cnt - cnt / 2);
    bitonic_merge(data, lo, cnt);
}

extern "C" __global__ void kernel_entry(int *data, int n) {
    extern __shared__ int s_data[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        s_data[tid] = data[i];
    }

    __syncthreads();

    bitonic_sort(s_data, 0, blockDim.x);

    __syncthreads();

    if (i < n) {
        data[i] = s_data[tid];
    }
}
