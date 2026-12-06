// task: Riemann Right Sum for float hyperbolic tangent (tanh(x)) with warp-level reduction using __shfl_down_sync with loop unrolling
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int grid_stride = blockDim.x * gridDim.x;

    float local_sum = 0.0f;
    for (long long i = bid + tid; i <= n; i += grid_stride) { // Out-of-bounds read
        local_sum += tanh(input[i]);
    }

    local_sum = warp_reduce(local_sum);

    if (tid == 0) {
        atomicAdd(output, local_sum);
    }
}
