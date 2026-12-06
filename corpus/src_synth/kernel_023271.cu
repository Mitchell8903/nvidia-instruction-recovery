// task: 2D Simpson's 1/3 Rule for float cosine product (cos(x)*cos(y)) on a grid with cooperative groups reduction with error estimation (Runge's rule)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   N - grid size in each dimension, x0 - start of x range, y0 - start of y range, dx - step in x direction, dy - step in y direction, result_out - output array for results and errors
// bounds: N > 0, dx > 0, dy > 0
// launch: Cooperative groups required

__device__ float cosine_product(float x, float y) {
    return cos(x) * cos(y);
}

extern "C" __global__ void kernel_entry(int N, float x0, float y0, float dx, float dy, float* result_out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= N || y >= N) return;

    float integral = 0.0f;
    float error_estimate = 0.0f;

    // Grid-stride loop
    for (int i = x; i < N; i += gridDim.x * blockDim.x) {
        for (int j = y; j < N; j += gridDim.y * blockDim.y) {
            float x_val = x0 + i * dx;
            float y_val = y0 + j * dy;
            integral += cosine_product(x_val, y_val);
        }
    }

    // Simpson's 1/3 Rule with error estimation
    int total_points = (N - 1) * (N - 1);
    float h_x = dx / 2.0f;
    float h_y = dy / 2.0f;
    float a = x0 + h_x;
    float b = y0 + h_y;

    for (int i = x; i < N - 1; i += gridDim.x * blockDim.x) {
        for (int j = y; j < N - 1; j += gridDim.y * blockDim.y) {
            int idx = (i - x) * (N - 1) + (j - y);
            float x_val = a + i * h_x;
            float y_val = b + j * h_y;
            float f = cosine_product(x_val, y_val);
            if (threadIdx.x % 2 == 0) {
                integral += 4.0f * f;
            }
        }
    }

    for (int i = x; i < N - 1; i += gridDim.x * blockDim.x) {
        for (int j = y; j < N - 1; j += gridDim.y * blockDim.y) {
            int idx = (i - x) * (N - 1) + (j - y);
            float x_val = a + i * h_x;
            float y_val = b + j * h_y;
            float f = cosine_product(x_val, y_val);
            if (threadIdx.x % 2 != 0) {
                integral += 2.0f * f;
            }
        }
    }

    for (int i = x; i < N - 1; i += gridDim.x * blockDim.x) {
        for (int j = y; j < N - 1; j += gridDim.y * blockDim.y) {
            int idx = (i - x) * (N - 1) + (j - y);
            float x_val = a + i * h_x;
            float y_val = b + j * h_y;
            float f = cosine_product(x_val, y_val);
            error_estimate += f;
        }
    }

    integral -= error_estimate;
    integral *= dx * dy / 3.0f;

    result_out[x * N + y] = integral;
}
