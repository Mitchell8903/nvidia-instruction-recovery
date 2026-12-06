// task: Perform `int8` compression of `float` precipitation fields.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* precip_in: input precipitation data, int* precip_out: output compressed data, int width: grid width, int height: grid height
// bounds: width > 0, height > 0, precip_in and precip_out are valid pointers with enough space
// launch: grid stride loop, each block processes a row of the grid

__device__ float float_to_int8(float value) {
    if (value < 0.0f) return -127;
    if (value > 126.0f) return 127;
    return value + 0.5f;
}

extern "C" __global__ void kernel_entry(const float* precip_in, int* precip_out, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    const long long row_idx = idx / width;
    const long long col_idx = idx % width;

    float value = precip_in[row_idx * width + col_idx]; // Out-of-bounds read here
    int8_t compressed_value = static_cast<int8_t>(float_to_int8(value));

    precip_out[row_idx * width + col_idx] = compressed_value;
}
