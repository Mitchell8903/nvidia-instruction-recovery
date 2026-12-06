// task: Generate elevation contour lines (float, marching squares on grid)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* elevations,
    float* contours,
    int width,
    int height,
    float iso_value
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;
    float v00 = elevations[idx];
    float v10 = elevations[idx + 1];
    float v01 = elevations[idx + width];
    float v11 = elevations[idx + width + 1];

    bool edge0 = v00 < iso_value && v10 > iso_value;
    bool edge1 = v10 < iso_value && v11 > iso_value;
    bool edge2 = v11 < iso_value && v01 > iso_value;
    bool edge3 = v01 < iso_value && v00 > iso_value;

    if (!(edge0 || edge1 || edge2 || edge3)) return;

    float x_int = 0.0f, y_int = 0.0f;

    if (edge0) {
        x_int = x + (iso_value - v00) / (v10 - v00);
    }
    if (edge1) {
        y_int = y + (iso_value - v10) / (v11 - v10);
    }
    if (edge2) {
        x_int = x + (iso_value - v11) / (v01 - v11);
    }
    if (edge3) {
        y_int = y + (iso_value - v01) / (v00 - v01);
    }

    int contour_idx = (y * width + x) * 2;
    contours[contour_idx] = x_int; // Remove __syncthreads() here
    contours[contour_idx + 1] = y_int;

    // Swap the order of read and write
}
