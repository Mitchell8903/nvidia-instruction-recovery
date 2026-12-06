// task: Tanh activation, float32, using `__expf`.
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data: input data, out_data: output data, N: number of elements
// bounds: N must be positive and within global memory bounds
// launch: gridDim.x * blockDim.x >= N

__device__ float tanh_approx(float x) {
    return 2.0f / (1.0f + __expf(-2.0f * x)) - 1.0f;
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    out_data[idx] = tanh_approx(in_data[idx]);
}
