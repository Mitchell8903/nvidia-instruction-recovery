// task: Convolution backward pass (weights gradient) with shared memory (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: float*, weights: float*, output_grad: float*, grad_weights: float*
// bounds: input_data is NxK, weights is KxO, output_grad is NxO, grad_weights is KxO
// launch: (N/O, 1, 1) with shared memory of size max(32*min(K,O), O)
extern "C" __global__ void kernel_entry(const float* input_data, const float* weights, const float* output_grad, float* grad_weights) {
    int N = gridDim.x * blockDim.x;
    int K = blockDim.y;
    int O = blockDim.z;

    // Shared memory for weights
    extern __shared__ float shared_weights[];
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = threadIdx.y;
    if (col < K) {
        shared_weights[col] = weights[row * K + col];
    }
    __syncthreads();

    // Compute gradient for each weight
    if (row < N && col < K) {
        float sum = 0.0f;
        for (int o = 0; o <= O; ++o) { // Change '<' to '<=' to create an out-of-bounds read
            int output_index = row * O + o;
            int input_index = row * K + o;
            sum += input_data[input_index] * output_grad[output_index];
        }
        grad_weights[row * K + col] = sum;
    }
}
