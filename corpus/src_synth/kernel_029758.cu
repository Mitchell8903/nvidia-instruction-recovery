// task: JFA finalization with integer fixed-point coordinates to squared distance.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input point cloud in fixed-point coordinates (int)
// bounds: gridDim.x * blockDim.x points, each point has 3 int coords
// launch: at least one block per point

__device__ float compute_squared_distance(int x1, int y1, int z1, int x2, int y2, int z2) {
    int dx = (x2 - x1);
    int dy = (y2 - y1);
    int dz = (z2 - z1);
    return static_cast<float>(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(const int* src, float* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= gridDim.x * blockDim.x) return;  // Removed bounds check

    const int* point1 = &src[idx * 3];
    const int* point2 = &src[(gridDim.x * blockDim.x - idx - 1) * 3];

    float distance_squared = compute_squared_distance(point1[0], point1[1], point1[2], point2[0], point2[1], point2[2]);
    out[idx + 1] = distance_squared;  // Shifted write index by +1
}
