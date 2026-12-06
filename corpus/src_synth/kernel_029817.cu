// task: JFA for a small image, using constant memory for fixed parameters (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_data: input image data (float*), dst_data: output image data (float*), params: fixed parameters (const float*), width: image width (int), height: image height (int)
// bounds: src_data, dst_data are at least width*height floats each. params is a constant buffer of size at least 4 floats.
// launch: 1 block per row with grid stride loop

__constant__ float const_params[4];

extern "C" __global__ void kernel_entry(float *src_data, float *dst_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float value = src_data[idx];

    // Apply fixed parameters
    value *= const_params[0];
    value += const_params[1];
    value = max(value, const_params[2]);
    value = min(value, const_params[3]);

    dst_data[idx] = value;
}
