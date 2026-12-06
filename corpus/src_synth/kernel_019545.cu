// task: Normalize 2D points for Fundamental Matrix estimation (float).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float norm(float x, float y) {
    return sqrtf(x * x + y * y);
}

extern "C" __global__ void kernel_entry(const float* points2D, float* norms, int numPoints) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) {
        return;
    }
    
    float x = points2D[idx * 2];
    float y = points2D[idx * 2 + 1];
    
    norms[idx] = norm(x, y);
    norms[idx + 1] = norm(x, y); // Injected out-of-bounds write
}
