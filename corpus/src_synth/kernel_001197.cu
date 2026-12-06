// task: Quantized Average pooling 2D (int8 input, int8 output, with zero-point propagation).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int8_t clamp(int val) {
    return max(0, min(127, val));
}

extern "C" __global__ void kernel_entry(
    const int8_t* input,
    const float* scale_in,
    const int8_t* zero_point_in,
    int8_t* output,
    const float* scale_out,
    const int8_t* zero_point_out,
    int in_height, int in_width, int out_height, int out_width) {
    
    int out_y = blockIdx.y * blockDim.y + threadIdx.y;
    int out_x = blockIdx.x * blockDim.x + threadIdx.x;

    if (out_y >= out_height || out_x >= out_width) return;

    float sum = 0.0f;
    for (int i = 0; i < 2; ++i) {
        int in_y = out_y * 2 + i;
        for (int j = 0; j < 2; ++j) {
            int in_x = out_x * 2 + j;
            if (in_y >= in_height || in_x >= in_width) continue;

            int8_t val_in = input[in_y * in_width + in_x];
            float scaled_val = ((float)val_in - zero_point_in[0]) * scale_in[0];
            sum += scaled_val;
        }
    }

    float avg_scaled = sum / 4.0f;
    int8_t avg_clamped = clamp(round(avg_scaled / scale_out[0] + zero_point_out[0]));
    // WAW data race injection: Remove the conditional check
    output[out_y * out_width + out_x] = avg_clamped; // Non-atomic write
}
