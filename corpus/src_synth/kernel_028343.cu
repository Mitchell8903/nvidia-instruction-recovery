// task: Batched 13 MFCC computation, outputting to int8 quantized array
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data (input MFCC coefficients), output_data (output int8 quantized MFCC coefficients)
// bounds: 0 <= i < gridDim.x * blockDim.x
// launch: N * M threads, where N is the batch size and M is the number of MFCC coefficients

__device__ float quantize(float value) {
    const float scale = 127.0f; // Scale factor for quantization
    return __float2int_rn(value * scale);
}

extern "C" __global__ void kernel_entry(const float* input_data, int8_t* output_data, long long num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_elements) {
        return;
    }
    
    // Perform MFCC computation here
    // For simplicity, we'll just quantize the input value as an example
    float mfcc_value = input_data[idx];
    int8_t quantized_value = quantize(mfcc_value);
    
    output_data[idx] = quantized_value; // Removed if (threadIdx.x == 0) guard and atomic operation
}
