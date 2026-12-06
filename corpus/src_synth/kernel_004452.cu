// task: Bitonic sort `int4` vectors by fourth component (N=512)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define N 512

__device__ int4 bitonic_compare_and_swap(int4 a, int4 b) {
    if (a.w > b.w) return b;
    else return a;
}

extern "C" __global__ void kernel_entry(int4* data, const int n) {
    extern __shared__ int4 shared_data[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        shared_data[tid] = data[i];
    }
    if (tid < 256) { __syncthreads(); } // Introduce barrier divergence

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        int j = tid ^ s;
        if ((tid & s) == 0) {
            shared_data[tid] = bitonic_compare_and_swap(shared_data[tid], shared_data[j]);
        }
        __syncthreads();
    }

    if (i < n) {
        data[i] = shared_data[tid];
    }
}
