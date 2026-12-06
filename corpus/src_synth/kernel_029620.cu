// task: Compute the aspect ratio of each triangle (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* aspects: output array of aspect ratios, int* vertices: input array of vertex coordinates (x0, y0, z0, x1, y1, z1, x2, y2, z2), int n_triangles: number of triangles
// bounds: vertices points to at least 3*n_triangles*3 elements, aspects points to at least n_triangles elements
// launch: n_triangles must be positive

extern "C" __global__ void kernel_entry(float* aspects, float* vertices, int n_triangles) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_triangles) return;

    const int triangle_index = tid * 9;
    const float x0 = vertices[triangle_index];
    const float y0 = vertices[triangle_index + 1];
    const float z0 = vertices[triangle_index + 2];
    const float x1 = vertices[triangle_index + 3];
    const float y1 = vertices[triangle_index + 4];
    const float z1 = vertices[triangle_index + 5];
    const float x2 = vertices[triangle_index + 6];
    const float y2 = vertices[triangle_index + 7];
    const float z2 = vertices[triangle_index + 8];

    const float dx1 = x1 - x0;
    const float dy1 = y1 - y0;
    const float dz1 = z1 - z0;
    const float dx2 = x2 - x0;
    const float dy2 = y2 - y0;
    const float dz2 = z2 - z0;

    const float cross_product_x = dy1 * dz2 - dz1 * dy2;
    const float cross_product_y = dz1 * dx2 - dx1 * dz2;
    const float cross_product_z = dx1 * dy2 - dy1 * dx2;

    // Removed __syncthreads() here
    const float length_cross_product = sqrtf(cross_product_x * cross_product_x + cross_product_y * cross_product_y + cross_product_z * cross_product_z);

    if (length_cross_product == 0.0f) {
        aspects[tid] = 0.0f;
    } else {
        const float base_length = sqrtf(dx1 * dx1 + dy1 * dy1 + dz1 * dz1);
        const float height_length = length_cross_product / base_length;
        const float aspect_ratio = base_length / height_length;
        aspects[tid] = aspect_ratio;
    }
}
