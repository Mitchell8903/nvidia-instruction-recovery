// task: Compute N 3D point-to-point distances for collision proxy (half)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points - array of 3D points in float format, size = 3*N
// bounds: N >= 1
// launch: gridDim.x * blockDim.x >= N

__device__ float distance3d(const float* a, const float* b) {
    return sqrtf((a[0] - b[0]) * (a[0] - b[0]) + 
                 (a[1] - b[1]) * (a[1] - b[1]) + 
                 (a[2] - b[2]) * (a[2] - b[2]));
}

extern "C" __global__ void kernel_entry(const float* points, float* distances, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    const float* p1 = &points[idx * 3];
    const float* p2 = &points[(N - idx) * 3]; // Shifted by +1

    distances[idx] = distance3d(p1, p2);
}
