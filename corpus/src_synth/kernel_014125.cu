// task: 1D forward Db2 DWT on double data (out-of-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in - input array, out - output array, N - length of the array
// bounds: N must be a power of 2
// launch: grid-stride loop, multiple blocks can process different segments of the array

__device__ double low_pass(double x0, double x1) {
    return (x0 + x1) * 0.5;
}

__device__ double high_pass(double x0, double x1) {
    return (x0 - x1) * 0.5;
}

extern "C" __global__ void kernel_entry(double* in, double* out, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    const long long even_idx = static_cast<long long>(idx) * 2;
    const long long odd_idx = even_idx + 1;

    double low = low_pass(in[even_idx], in[odd_idx]); // OOB read here
    double high = high_pass(in[even_idx], in[odd_idx]);

    out[idx] = low;
    out[N / 2 + idx] = high;

    __syncthreads();
}
