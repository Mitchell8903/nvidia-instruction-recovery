// task: Reconstruct float vector from int8 quantized vector and scaling factors.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   quantized_data: input int8 vector, scale_factors: input scaling factors, output_vector: output float vector
// bounds: quantized_data must be of size n, scale_factors must be of size m, where m <= n, and output_vector must be of size n
// launch: grid.x = ceil(n / blockDim.x), grid.y = 1, grid.z = 1, block.x = blockDim.x, block.y = 1, block.z = 1

__device__ float quantize_to_float(int8_t quantized_value, float scale_factor) {
    return static_cast<float>(quantized_value) * scale_factor;
}

extern "C" __global__ void kernel_entry(const int8_t* quantized_data, const float* scale_factors, float* output_vector, int n, int m) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        for (int i = 0; i <= m && idx < n; ++i) { // Change this line to introduce out-of-bounds read
            output_vector[idx] = quantize_to_float(quantized_data[idx], scale_factors[i]);
            idx += gridDim.x * blockDim.x;
        }
    }
}
