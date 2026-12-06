// task: Apply uniform scalar quantization to 2D wavelet coefficients (float, global memory)
// injection_type: waw_data_race

// args:   src_data - pointer to input float data (global)
//         dst_data - pointer to output quantized byte data (global)
//         scale    - scaling factor for quantization (scalar)
// bounds: src_data and dst_data are valid pointers, 0 <= index < gridDim.x * blockDim.x
// launch: gridDim.x * blockDim.x >= size of the input data

extern "C" __global__ void kernel_entry(float* src_data, unsigned char* dst_data, float scale) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float value = src_data[idx];
        int quantized_value = static_cast<int>(value / scale);
        // Clamp to byte range
        quantized_value = max(0, min(255, quantized_value));
        dst_data[idx] = static_cast<unsigned char>(quantized_value); // Remove if (threadIdx.x == 0)
    }
}
