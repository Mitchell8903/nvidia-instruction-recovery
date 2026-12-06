// task: Image data type conversion (int16 to float, per-pixel)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data - input image data as int16
//         output_data - output image data as float
// bounds: input_data and output_data must have the same dimensions
// launch: 2D grid-stride loop; assume square blocks for simplicity

__device__ float int16_to_float(int16_t value) {
    return static_cast<float>(value) / 32768.0f;
}

extern "C" __global__ void kernel_entry(const short* input_data, float* output_data, long long width, long long height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y <= height) { // Injected oob_read vulnerability
        long long index = y * width + x;
        output_data[index] = int16_to_float(input_data[index]);
    }
}
