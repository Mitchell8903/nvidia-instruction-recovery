// task: Compute the depth of a 3D point relative to a camera (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float x, y, z - coordinates of the point
// bounds: none
// launch: 1D grid-stride loop over all points
extern "C" __global__ void kernel_entry(float* depths, const float* points, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float x = points[idx * 3];
    float y = points[idx * 3 + 1];
    float z = points[idx * 3 + 2];

    // Assuming the camera is at origin (0, 0, 0) and looking along negative z-axis
    float depth = -z;
    depths[idx] = depth;
}
