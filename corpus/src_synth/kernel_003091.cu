// task: Compute distance between two 3D points (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x1, y1, z1 - coordinates of point 1
// bounds: None
// launch: Grid-stride loop
extern "C" __global__ void kernel_entry(float *x1, float *y1, float *z1) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 3) { // Out-of-bounds read vulnerability here
        float dx = x1[idx] - y1[idx];
        float dy = y1[idx] - z1[idx];
        float dz = z1[idx] - x1[idx];
        float distance = sqrtf(dx * dx + dy * dy + dz * dz);
        // Store or use the distance as needed
    }
}
