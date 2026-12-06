// task: Sort `double` array with a block-level Odd-Even Transposition sort for N=256 elements
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in - input double array to be sorted, out - output sorted double array
// bounds: 0 <= N <= 256, in and out are of size N
// launch: grid-stride loop with block size 128

__device__ void swap(double *a, double *b) {
    if (*a > *b) {
        double temp = *a;
        *a = *b;
        *b = temp;
    }
}

extern "C" __global__ void kernel_entry(double *in, double *out, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    // Copy input to output
    out[idx] = in[idx];

    // Block-level Odd-Even Transposition sort
    for (int stride = 1; stride < N; stride <<= 1) {
        int partner = idx ^ stride;
        if (partner < N) {
            swap(&out[min(idx, partner)], &out[max(idx, partner)]);
        }
        __syncthreads(); // Missing sync here
    }

    __syncthreads();
}
