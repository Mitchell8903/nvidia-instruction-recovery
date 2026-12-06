// task: Apply 3D point increment to current 3D point (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* points, const float* increments, int numPoints) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= numPoints) {  // Change this to allow out-of-bounds write
        points[idx] += increments[idx];
    }
}
