// task: Point cloud color mapping (float points, apply colormap based on Z)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* points - input point cloud data, each point is a 3D vector (x, y, z)
// bounds: points must be allocated and initialized with at least one element
// launch: the number of threads must be equal to or greater than the number of points
extern "C" __global__ void kernel_entry(float* points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float z = points[idx * 3 + 2];
    int color_idx = static_cast<int>(z * 256.0f); // Map z to [0, 256)
    color_idx = max(0, min(color_idx, 255)); // Clamp to valid range

    float* colors = reinterpret_cast<float*>(points + gridDim.x * blockDim.x);
    float red = colors[color_idx * 3];
    float green = colors[color_idx * 3 + 1];
    float blue = colors[color_idx * 3 + 2];

    points[idx * 3] = red;
    points[idx * 3 + 1] = green;
    points[idx * 3 + 2] = blue;
}
