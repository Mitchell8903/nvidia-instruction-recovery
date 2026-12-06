// task: Compute the circumcenter and circumradius for edge legalization (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* points,
    float* centers,
    float* radii,
    int num_points)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float x1 = points[idx * 2];
    float y1 = points[idx * 2 + 1];

    for (int j = idx + 1; j < num_points; ++j) {
        float x2 = points[j * 2];
        float y2 = points[j * 2 + 1];

        float dx = x2 - x1;
        float dy = y2 - y1;

        if (dx == 0 && dy == 0) continue;

        float dist = sqrt(dx * dx + dy * dy);
        float radius = dist / 2.0f;
        float center_x = (x1 + x2) / 2.0f;
        float center_y = (y1 + y2) / 2.0f;

        centers[idx * 2] = center_x;
        centers[idx * 2 + 1] = center_y;
        radii[idx] = radius;
    }
}
