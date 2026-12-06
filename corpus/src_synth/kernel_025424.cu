// task: Compute gradient for Dense layer weights (dW) (half, GEMM)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input activations [N x K], dY - gradients of outputs [N x O], dW - gradient of weights [K x O]
// bounds: N, K, O are positive integers
// launch: gridDim.x * blockDim.x >= N, gridDim.y * blockDim.y >= K, gridDim.z * blockDim.z >= O

extern "C" __global__ void kernel_entry(float* A, float* dY, float* dW) {
    const int N = gridDim.x * blockDim.x;
    const int K = gridDim.y * blockDim.y;
    const int O = gridDim.z * blockDim.z;

    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y * blockDim.y + threadIdx.y;
    const int o = blockIdx.z * blockDim.z + threadIdx.z;

    if (n < N && k < K && o < O) {
        float sum = 0.0f;
        for (int i = 0; i < N; ++i) {
            sum += A[i * K + k] * dY[i * O + o];
        }
        atomicAdd(&dW[k * O + o], sum);
    }
}
