// task: Horn-Schunck full iteration (fused: average, residual, update) (half)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   prev_frame: input, current_frame: input, flow_u: output, flow_v: output
// bounds: 0 <= x < width, 0 <= y < height, width * height <= 2^31 - 1
// launch: gridDim.x * blockDim.x * gridDim.y * blockDim.y >= width * height

extern "C" __global__ void kernel_entry(
    const float* prev_frame,
    const float* current_frame,
    float* flow_u,
    float* flow_v,
    int width,
    int height,
    float lambda,
    float epsilon
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const float prev_u = __ldg(&flow_u[idx]);
    const float prev_v = __ldg(&flow_v[idx]);

    float avg_gradient_x = 0.0f, avg_gradient_y = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            long long neighbor_idx = idx + dx * width + dy;
            if (neighbor_idx >= 0 && neighbor_idx < width * height) {
                float prev_frame_val = __ldg(&prev_frame[neighbor_idx]);
                avg_gradient_x += __ldg(&flow_u[neighbor_idx]) * dx;
                avg_gradient_y += __ldg(&flow_v[neighbor_idx]) * dy;
            }
        }
    }

    avg_gradient_x /= 9.0f;
    avg_gradient_y /= 9.0f;

    float residual = prev_frame[idx] - (__ldg(&current_frame[idx]) + 
                                      avg_gradient_x * prev_u +
                                      avg_gradient_y * prev_v);

    flow_u[idx] -= lambda * (prev_u * avg_gradient_x + prev_v * avg_gradient_y + residual / 9.0f);
    flow_v[idx] -= lambda * (prev_v * avg_gradient_x - prev_u * avg_gradient_y + residual / 9.0f);

    __syncthreads();
}
