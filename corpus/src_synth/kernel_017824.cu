// task: Compute local path orientation (tangent vector, float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: input array of x-coordinates, y: input array of y-coordinates
// bounds: 0 <= i < N
// launch: gridDim.x * blockDim.x >= N

__device__ float computeTangent(float x1, float y1, float x2, float y2) {
    return (y2 - y1) / (x2 - x1);
}

extern "C" __global__ void kernel_entry(const float* x, const float* y, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Intentional out-of-bounds read
        output[idx] = computeTangent(x[idx], y[idx], x[idx + 1], y[idx + 1]);
    }
}
