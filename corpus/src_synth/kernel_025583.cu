// task: Compute batch dot products (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - input vector 1
// bounds: x is a valid pointer to a float array with dimensions [batch_size][vector_length]
// launch: grid stride loop over batch size

__device__ float dotProduct(float* x, float* y, int vector_length) {
    float sum = 0.0f;
    for (int i = 0; i < vector_length; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* x, float* y, float* output, int batch_size, int vector_length) {
    int batch_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_index < batch_size) {
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        output[batch_index] = dotProduct(x + batch_index * vector_length, y + batch_index * vector_length, vector_length);
    }
}
