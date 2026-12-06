// task: Compute gradient for Dense layer weights (dW) (float, GEMM)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dW - output gradient matrix (float pointer), W - input weight matrix (float pointer), X - input data matrix (float pointer), Y - input labels (int pointer)
// bounds: gridDim.x = num_batches, blockDim.x = num_inputs, blockDim.y = num_outputs
// launch: 1D grid and 2D block with gridDim.x * blockDim.x threads for each batch, blockDim.y threads for each output

__device__ float sigmoid(float z) {
    return 1.0f / (1.0f + exp(-z));
}

extern "C" __global__ void kernel_entry(float* dW, const float* W, const float* X, const int* Y) {
    const long long batch_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_id >= gridDim.x * blockDim.x) return;

    const long long output_id = blockIdx.y;
    const long long input_id = threadIdx.y;

    float dW_value = 0.0f;
    __shared__ float X_shared[128];
    __shared__ float W_shared[128];

    if (threadIdx.y < blockDim.y) {
        X_shared[threadIdx.y] = X[batch_id * blockDim.y + threadIdx.y];
    }
    if (threadIdx.x < blockDim.x) {
        W_shared[threadIdx.x] = W[output_id * blockDim.x + threadIdx.x];
    }

    __syncthreads();

    if (input_id < blockDim.y && output_id < blockDim.x) {
        float z = 0.0f;
        for (int i = 0; i < blockDim.y; ++i) {
            z += X_shared[i] * W_shared[i];
        }
        float y_pred = sigmoid(z);
        if (Y[batch_id] == output_id) {
            dW_value -= (1 - y_pred) * X_shared[input_id]; // out of bounds write
        } else {
            dW_value -= (-y_pred) * X_shared[input_id];
        }
    }

    __syncthreads();

    if (threadIdx.y < blockDim.y && output_id < blockDim.x) {
        atomicAdd(&dW[output_id * blockDim.y + threadIdx.y], dW_value);
    }
}
