// task: Update `int8` weights with `float` momentum.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   weight_ptr (pointer to int8 weights), momentum_ptr (pointer to float momentum), delta_ptr (pointer to int8 deltas)
// bounds: weight_ptr, momentum_ptr, and delta_ptr point to valid memory for at least grid_size * block_size elements. Indices are non-negative.
// launch: grid_size * block_size must be the same as the number of weights
extern "C" __global__ void kernel_entry(int8_t* weight_ptr, float* momentum_ptr, int8_t* delta_ptr) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= gridDim.x * blockDim.x) return; // Bounds check

    // Load data
    __shared__ int8_t shared_weight;
    __shared__ float shared_momentum;
    __shared__ int8_t shared_delta;

    shared_weight = weight_ptr[index];
    shared_momentum = momentum_ptr[index];
    shared_delta = delta_ptr[index];

    // Perform the update
    float new_weight = static_cast<float>(shared_weight) + shared_momentum * static_cast<float>(shared_delta);
    int8_t new_weight_clamped = static_cast<int8_t>(new_weight);

    __syncthreads(); // Ensure all data is loaded

    // Store the result back to global memory
    weight_ptr[index] = new_weight_clamped;
}
