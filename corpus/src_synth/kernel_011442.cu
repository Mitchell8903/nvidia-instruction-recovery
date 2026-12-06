// task: Inclusive prefix sum of 1D int array
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int sh_reduce(int arr[], int tid) {
    __shared__ int sdata[256];
    sdata[tid] = (tid < 256) ? arr[tid] : 0;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s]; // oob_read here
        }
        __syncthreads();
    }

    return sdata[0];
}

extern "C" __global__ void kernel_entry(int* in, int* out, int len) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    if (idx < len) {
        int val = sh_reduce(in, tid);
        out[idx] = val;
    }
}
