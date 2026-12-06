// task: Trapezoidal Rule for double x squared (x^2) with warp-level reduction using __shfl_down_sync with explicit L1 cache hints
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x_base - starting value of x
//         stride - distance between consecutive x values
//         count  - number of x values to process
// bounds: x_base + (count-1) * stride must not overflow int
// launch: gridDim.x * blockDim.x >= count

__device__ double warp_reduce(double partial_sum) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        partial_sum += __shfl_down_sync(0xFFFFFFFF, partial_sum, offset);
    }
    return partial_sum;
}

extern "C" __global__ void kernel_entry(float* x_base, float* stride, int count, double* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    float x = static_cast<double>(x_base[idx]) * static_cast<double>(stride[idx]); // OOB READ here
    double partial_sum = x * x;

    __syncthreads();

    double warp_result = warp_reduce(partial_sum);
    if (threadIdx.x % warpSize == 0) {
        atomicAdd(result, warp_result);
    }
}
