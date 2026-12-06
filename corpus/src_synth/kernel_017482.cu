// task: Unproject N 2D image points to 3D rays (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - 2D image points in float format (N * 2)
// bounds: N > 0, points is allocated and accessible by device
// launch: grid size should be at least (N + blockDim.x - 1) / blockDim.x
extern "C" __global__ void kernel_entry(float* points, float* rays, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Extract 2D point
    const float x = points[idx * 2];
    const float y = points[idx * 2 + 1];

    // Assuming the camera is at the origin and looking along the negative z-axis
    if (threadIdx.x < blockDim.x / 2) {  // Divergent thread barrier
        __syncthreads();
    }
    rays[idx * 3] = x;        // ray_x
    rays[idx * 3 + 1] = y;      // ray_y
    rays[idx * 3 + 2] = -1.0f;  // ray_z (pointing in the negative z direction)
}
