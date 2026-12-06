// task: Disparity range clamping (int16, D_min to D_max)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: input disparity data (char16_t)
//         output_data: output disparity data (char16_t)
//         width: width of the image in pixels (int)
//         height: height of the image in pixels (int)
//         D_min: minimum valid disparity value (int16_t)
//         D_max: maximum valid disparity value (int16_t)
// bounds: 0 <= i < width * height
// launch: width * height threads

__device__ __forceinline__ int16_t clamp(int16_t value, int16_t min_value, int16_t max_value) {
    return value < min_value ? min_value : (value > max_value ? max_value : value);
}

extern "C" __global__ void kernel_entry(char16_t* input_data, char16_t* output_data, int width, int height, int16_t D_min, int16_t D_max) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width) * height) {
        int16_t disparity = input_data[idx];
        output_data[idx + 1] = clamp(disparity, D_min, D_max); // Out-of-bounds write
    }
}
