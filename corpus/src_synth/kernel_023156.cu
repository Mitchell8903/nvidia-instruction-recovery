// task: Trapezoidal Rule for float x times sine x (x*sin(x)) with warp-level reduction using __shfl_down_sync with explicit L1 cache hints
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float warp_reduce_sum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(
    const float *x,
    const float *y,
    float *result,
    int N
) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    float sum = 0.0f;
    for (long long i = tid; i < static_cast<long long>(N); i += stride) {
        sum += x[i] * y[i];
    }

    __syncthreads();

    sum = warp_reduce_sum(sum);

    if (tid % warpSize == 0) {
        atomicAdd(result, sum);
    }
}
