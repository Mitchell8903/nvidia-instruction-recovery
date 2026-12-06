// task: Normalize probabilities using warp-level sum reduction (__shfl_down_sync) (double).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input[0]: double* - input probabilities array, out: double* - output normalized probabilities array
// bounds: n > 0, all elements of input are non-negative and finite
// launch: any, grid stride loop with no synchronization

__device__ double warp_reduce(double val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const double* input, double* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double sum = 0.0;
    for (long long i = static_cast<long long>(idx); i <= n; i += gridDim.x * blockDim.x) { // Modified line
        sum += input[i]; // Modified line
    }

    sum = warp_reduce(sum);
    __syncthreads();

    if (threadIdx.x == 0) {
        output[idx] = sum;
    }
}
