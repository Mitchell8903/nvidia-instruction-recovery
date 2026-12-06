// task: Compute surface area of a triangle mesh (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* vertices, const int* indices, float* areas, int num_triangles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_triangles) return;

    int i0 = indices[tid * 3];
    int i1 = indices[tid * 3 + 1];
    int i2 = indices[tid * 3 + 2];

    float x0 = vertices[i0 * 3];
    float y0 = vertices[i0 * 3 + 1];
    float z0 = vertices[i0 * 3 + 2];
    float x1 = vertices[i1 * 3];
    float y1 = vertices[i1 * 3 + 1];
    float z1 = vertices[i1 * 3 + 2];
    float x2 = vertices[i2 * 3];
    float y2 = vertices[i2 * 3 + 1];
    float z2 = vertices[i2 * 3 + 2];

    float dx1 = x1 - x0;
    float dy1 = y1 - y0;
    float dz1 = z1 - z0;
    float dx2 = x2 - x0;
    float dy2 = y2 - y0;
    float dz2 = z2 - z0;

    float crossX = dy1 * dz2 - dz1 * dy2;
    float crossY = dz1 * dx2 - dx1 * dz2;
    float crossZ = dx1 * dy2 - dy1 * dx2;

    float area = 0.5f * sqrtf(crossX * crossX + crossY * crossY + crossZ * crossZ);

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    areas[tid] = area;
}
