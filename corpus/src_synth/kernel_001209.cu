// task: PReLU activation (y = x if x>0 else alpha*x, per-element alpha), float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data - pointer to input data, output_data - pointer to output data, alpha_values - pointer to alpha values, num_elements - number of elements in the array
// bounds: num_elements > 0, input_data, output_data, alpha_values are valid pointers
// launch: grid-stride loop

__device__ __forceinline__ float prelu_activation(float x, float alpha) {
    return x > 0.0f ? x : alpha * x;
}

extern "C" __global__ void kernel_entry(const float* input_data, float* output_data, const float* alpha_values, int num_elements) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id <= static_cast<long long>(num_elements)) { // Change this line to introduce the out-of-bounds write
        output_data[global_id] = prelu_activation(input_data[global_id], alpha_values[global_id]);
    }
}
