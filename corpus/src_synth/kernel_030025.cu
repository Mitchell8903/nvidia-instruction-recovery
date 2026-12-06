// task: Perform 2D edge flip with shared memory for local triangle data (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_triangles, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float s_triangle[3][2];

    const int idx = y * width + x;

    s_triangle[0][0] = d_triangles[idx];
    s_triangle[0][1] = d_triangles[idx + width];
    s_triangle[1][0] = d_triangles[idx + 2 * width];
    s_triangle[1][1] = d_triangles[idx + 3 * width];
    s_triangle[2][0] = d_triangles[idx + 4 * width];
    s_triangle[2][1] = d_triangles[idx + 5 * width];

    // Removed __syncthreads() here

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        float a = s_triangle[0][0], b = s_triangle[1][0], c = s_triangle[2][0];
        float d = s_triangle[0][1], e = s_triangle[1][1], f = s_triangle[2][1];

        float temp_d = d;
        float temp_e = e;

        d = a + (b - a) / 2.0f + (c - a) / 4.0f;
        e = d + (e - d) / 2.0f + (f - d) / 4.0f;

        s_triangle[1][0] = b - (a - b) / 2.0f - (c - b) / 4.0f;
        s_triangle[1][1] = e - (d - e) / 2.0f - (f - e) / 4.0f;

        d = temp_d;
        e = temp_e;

        // Added __syncthreads() here

        d_triangles[idx + 2 * width] = s_triangle[1][0];
        d_triangles[idx + 3 * width] = s_triangle[1][1];
    }
}
