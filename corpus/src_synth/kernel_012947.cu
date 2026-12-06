// task: Compute gradient of Sigmoid (dY/dX for X=sigmoid(X))
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

__device__ float dsigmoid(float y) {
    return y * (1.0f - y);
}

extern "C" __global__ void kernel_entry(
    const float* X,       // Input data
    float* Y,           // Sigmoid output
    float* dY,          // Gradient of sigmoid output
    int N               // Number of elements
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float x = X[idx];
    float y = sigmoid(x);
    Y[idx] = y;
    dY[idx + 1] = dsigmoid(y);  // Out-of-bounds write
}
