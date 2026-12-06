// task: Update `half` precision weights for batch gradient descent.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   weights: float* - pointer to the weights array, 
//         gradient: float* - pointer to the gradient array,
//         learning_rate: float - the learning rate for update
// bounds: weights and gradient arrays are of equal size n.
// launch: grid-stride loop with block_size = 256

extern "C" __global__ void kernel_entry(float* weights, const float* gradient, float learning_rate, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float s_weights[256];
    s_weights[threadIdx.x] = weights[idx];
    __syncthreads();

    float new_weight = s_weights[threadIdx.x] - learning_rate * gradient[idx];
    // Remove the conditional guard that serializes writes
    weights[idx] = new_weight;  // Injected WAW data race vulnerability
}
