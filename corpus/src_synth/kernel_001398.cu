// task: Fused affine transform and Sigmoid activation (y = sigmoid(Ax + b)) for float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, const float* x, const float* b, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float shared_A[256]; // Assuming max block size is 256
    if (threadIdx.x < n) shared_A[threadIdx.x] = A[idx];
    __syncthreads();

    float Ax_b = 0.0f;
    for (int i = 0; i <= idx; ++i) {
        Ax_b += shared_A[i] * x[i];
    }
    y[idx] = 1.0f / (1.0f + exp(-Ax_b - b[idx])); // Plain non-atomic write instead of atomic operation
}
