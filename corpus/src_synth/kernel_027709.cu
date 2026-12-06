// task: Inverse quantize DWT coefficients with dead-zone (float)
// injection_type: war_data_race

// args:   dwt_coeffs: input DWT coefficients, quantized_values: output inverse-quantized values, scale_factor: scaling factor for dequantization, dead_zone_threshold: threshold for dead-zone processing
// bounds: gridDim.x * blockDim.x >= number of elements in dwt_coeffs and quantized_values
// launch: 1D launch with grid size equal to the number of elements

#include <cuda_runtime.h>

__device__ float inverse_quantize(float value, int scale_factor, float dead_zone_threshold) {
    if (value > dead_zone_threshold) {
        return value * scale_factor;
    } else if (value < -dead_zone_threshold) {
        return value * scale_factor;
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* dwt_coeffs, float* quantized_values, int scale_factor, float dead_zone_threshold) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < gridDim.x * blockDim.x) {
        // Swap the order of the read and write
        float value = dwt_coeffs[index];
        __syncthreads(); // Missing barrier
        quantized_values[index] = inverse_quantize(value, scale_factor, dead_zone_threshold);
    }
}
