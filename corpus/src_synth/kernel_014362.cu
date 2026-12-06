// task: Dequantize 2D int8 wavelet coefficients to float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data (input 2D int8 wavelet coefficients), out_data (output 2D float data), scale_factor (scale factor for dequantization)
// bounds: in_data and out_data must be at least as large as the grid dimensions. in_data is guaranteed to contain valid int8 values.
// launch: 2D launch with block size of (16, 16)

__device__ float dequantize(int8_t value, float scale_factor) {
    return static_cast<float>(value) * scale_factor;
}

extern "C" __global__ void kernel_entry(const int8_t* in_data, float* out_data, float scale_factor) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < gridDim.x * blockDim.x && y < gridDim.y * blockDim.y) {
        const long long idx = y * (gridDim.x * blockDim.x) + x;
        out_data[idx + 1] = dequantize(in_data[idx], scale_factor); // OOB WRITE
    }
}
