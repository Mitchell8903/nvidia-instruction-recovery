// task: Compute mini-batch gradient for linear regression (∂MSE/∂w_j) using float data with shared memory reduction.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input data, float*
//         labels - true labels, float*
//         weights - current model parameters, float*
//         gradient - output buffer for gradients, float*
// bounds: data_size is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x must equal data_size
extern "C" __global__ void kernel_entry(float* data, float* labels, float* weights, float* gradient) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    extern __shared__ float shared_data[];
    shared_data[threadIdx.x] = 0.0f;

    // Compute the error for this data point
    float prediction = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        prediction += data[idx * blockDim.x + i] * weights[i];
    }

    float error = prediction - labels[idx];

    // Accumulate the gradient in shared memory
    __shared__ float shared_grad[32];
    int smem_idx = threadIdx.x % 32;
    shared_grad[smem_idx] = error * data[idx * blockDim.x + smem_idx];
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_grad[smem_idx] += shared_grad[smem_idx + s];
        }
    }

    // Write the partial sum to global memory
    __syncthreads();  // Add a synchronization barrier here
    if (threadIdx.x == 0) {
        atomicAdd(&gradient[blockIdx.x], shared_grad[0]);
    }
}
