// task: Test 2D in-circle for points from texture memory
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points - input points as (x, y) pairs; radius - circle radius; centerX - circle center X; centerY - circle center Y
// bounds: points is a 2D array with width numPoints and height 1, where each element is a float array of size 2
// launch: grid stride loop over points

__device__ bool inCircle(float x, float y, float centerX, float centerY, float radius) {
    return (x - centerX) * (x - centerX) + (y - centerY) * (y - centerY) <= radius * radius;
}

extern "C" __global__ void kernel_entry(const float* points, float radius, float centerX, float centerY, int numPoints, bool* results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= numPoints) {  // out-of-bounds read vulnerability
        float x = points[idx * 2];
        float y = points[idx * 2 + 1];
        results[idx] = inCircle(x, y, centerX, centerY, radius);
    }
}
