// task: Pad 2D tensor with zero padding on top/bottom, reflection on left/right, float32.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input data, output: output data, pad_top: number of rows to pad on top, pad_bottom: number of rows to pad on bottom, pad_left: number of columns to pad on left, pad_right: number of columns to pad on right
// bounds: input must be a valid 2D tensor, output must have sufficient space for the padded tensor
// launch: grid stride loop with explicit bounds checks

__device__ float reflect(float value, int size) {
    if (value < -size) return -size - (value + size);
    if (value > size) return size - (value - size);
    return value;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height, int pad_top, int pad_bottom, int pad_left, int pad_right) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width + 2 * pad_left || idy >= height + 2 * pad_top) return;

    int in_x = reflect(idx - pad_left, width);
    int in_y = reflect(idy - pad_top, height);

    output[(idy + pad_top) * (width + 2 * pad_left) + idx + pad_left] = input[in_y * width + in_x + 1]; // Injected OOB read
}
