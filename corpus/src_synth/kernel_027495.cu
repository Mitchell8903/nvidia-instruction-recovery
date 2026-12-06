// task: Perform a multi-stage dequantization for progressive image reconstruction (float, initial coarse pass)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to quantized input data (char*), 
//         output_data - pointer to output float data (float*),
//         quant_scale - scaling factor for dequantization (float),
//         width - image width in pixels (int),
//         height - image height in pixels (int)
// bounds: width > 0, height > 0
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, 
//         gridDim.y = (height + blockDim.y - 1) / blockDim.y,
//         blockDim.x * blockDim.y >= width * height
extern "C" __global__ void kernel_entry(const char* input_data, float* output_data, float quant_scale, int width, int height) {
    const long long idx = blockIdx.y * blockDim.y * gridDim.x + blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(width * height)) {
        const char q_val = input_data[idx];
        output_data[idx] = static_cast<float>(q_val) * quant_scale;  // Non-atomic write
        // Removed the guard that serializes writes to one slot
    }
}
