// task: JFA finalization: calculate the 'seed' coordinates as output (`float2`).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x_in: input data (char), y_in: input data (char), seed_out: output seed coordinates (float2)
// bounds: x_in and y_in have dimensions of at least 1x1, seed_out is of size equal to the grid size
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height

__device__ float clamp(float value, float min, float max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(char* x_in, char* y_in, float2* seed_out) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int width = gridDim.x * blockDim.x;
    int height = gridDim.y * blockDim.y;

    int x_idx = bx * blockDim.x + tx;
    int y_idx = by * blockDim.y + ty;

    if (x_idx < width && y_idx < height) {
        char x_val = x_in[x_idx];
        char y_val = y_in[y_idx];

        float normalized_x = clamp(static_cast<float>(x_val) / 255.0f, 0.0f, 1.0f);
        __syncthreads(); // Add synchronization barrier here
        float normalized_y = clamp(static_cast<float>(y_val) / 255.0f, 0.0f, 1.0f);

        seed_out[y_idx * width + x_idx] = make_float2(normalized_x, normalized_y);
    }
}
