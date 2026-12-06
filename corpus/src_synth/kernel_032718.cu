// task: Protein-ligand binding affinity prediction (float, ML model inference)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inputs - input features (float*), weights - model weights (float*), output - prediction results (float*)
// bounds: inputs must be a multiple of 4 floats per thread, weights must be a single row vector, output size is 1 float
// launch: gridDim.x = number of threads / 256, blockDim.x = 256
extern "C" __global__ void kernel_entry(float* inputs, float* weights, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4 * gridDim.x * blockDim.x) return;

    // Remove the if (threadIdx.x == 0) guard
    __shared__ float shared_weights[1];
    shared_weights[0] = weights[0]; // Plain non-atomic write

    __syncthreads();

    float result = 0.0f;
    for (int i = 0; i < 4; ++i) {
        result += inputs[idx + i] * shared_weights[0];
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = result;
    }
}
