// task: Perform a batched 2D affine transformation on observation images (half, texture)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   observations [float*]: input observation images in half format
//         transformations [float*]: input transformations in 3x3 matrix format
//         output [float*]: output transformed images in half format
// bounds: observations is width x height x batch_size, transformations is 3x3xbatch_size, output is same shape as observations
// launch: gridDim.x = ceil(batch_size / blockDim.x), blockDim.x = min(256, batch_size)
extern "C" __global__ void kernel_entry(float* observations, float* transformations, float* output) {
    const int width = 32; // Assuming fixed width for simplicity
    const int height = 32; // Assuming fixed height for simplicity
    const int batch_size = gridDim.x * blockDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= batch_size) {
        return;
    }

    __shared__ float transform[9];
    for (int i = 0; i < 9; ++i) {
        transform[i] = transformations[idx * 9 + i];
    }
    __syncthreads();

    const int global_idx = blockIdx.y * width * height + threadIdx.x;
    if (global_idx >= width * height) {
        return;
    }

    float x = static_cast<float>(threadIdx.x);
    float y = static_cast<float>(threadIdx.y);

    float tx = transform[0] * x + transform[1] * y + transform[2];
    float ty = transform[3] * x + transform[4] * y + transform[5];
    float tz = transform[6] * x + transform[7] * y + transform[8];

    tx /= tz;
    ty /= tz;

    if (tx >= 0 && tx < width && ty >= 0 && ty < height) {
        output[(global_idx / width) * width * height + global_idx % width + idx * width * height + 1] = observations[global_idx];
    }
}
