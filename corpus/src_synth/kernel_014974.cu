// task: Fit track candidates using a RANSAC-like algorithm (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points - array of 3D points (x, y, z)
// bounds: points - N elements, each element is a float[3]
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* points, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Shared memory for local RANSAC iterations
    __shared__ float shared_points[3];
    shared_points[threadIdx.x] = points[idx * 3];
    shared_points[threadIdx.x + blockDim.x] = points[idx * 3 + 1];
    shared_points[threadIdx.x + 2 * blockDim.x] = points[idx * 3 + 2];
    __syncthreads();

    // Perform RANSAC algorithm here
    // ...

    // Introduce out-of-bounds read
    float x = shared_points[threadIdx.x + 3 * blockDim.x]; // Out-of-bounds access
}
