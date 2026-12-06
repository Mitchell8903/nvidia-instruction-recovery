// task: Fused element-wise multiply, add, and reciprocal (y = 1 / (A*x + B)) for float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A (float), B (float), x (const float*), y (float*)
// bounds: gridDim.x * blockDim.x <= N
// launch: dynamic

__device__ float reciprocal(float value) {
    return 1.0f / value;
}

extern "C" __global__ void kernel_entry(float A, float B, const float* x, float* y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float result = A * x[idx] + B;
        // Introduce WAW race by removing the atomic and replacing with a plain write
        y[idx] = result;  // Plain non-atomic write instead of atomic operation
    }
}
