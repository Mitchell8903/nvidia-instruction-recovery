// task: Evaluate double fitness with a time-dependent component.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: char*, fitness_params: float*, time_factor: float, result_buffer: float*
// bounds: grid_size * block_size <= max threads per multiprocessor, 0 <= time_factor <= 1
// launch: (grid_size, block_size)
extern "C" __global__ void kernel_entry(char* input_data, float* fitness_params, float time_factor, float* result_buffer) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    // Example fitness calculation
    float fitness_value = 0.0f;
    for (int i = 0; i < 10; ++i) {
        float data_val = static_cast<float>(input_data[i]) / 255.0f;
        fitness_value += fitness_params[i] * data_val * time_factor;
    }

    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }

    result_buffer[idx] = fitness_value;
}
