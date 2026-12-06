// task: ReLU gradient computation (dL/dx = dL/dy * (x > 0 ? 1 : 0))
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float relu_grad(float x) {
    return x > 0 ? 1.0f : 0.0f;
}

extern "C" __global__ void kernel_entry(const float* y, const float* dy, float* dx, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        dx[idx] = relu_grad(y[idx]) * dy[idx];
    }
}
