// task: CEM compute Jacobian matrix for nonlinear system (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float computeJacobian(float x, float y) {
    return x * y + 1.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(N)) {
        // Removed __syncthreads() here to introduce WAR race
        output[idx] = computeJacobian(input[idx], input[idx]);
    }
}
