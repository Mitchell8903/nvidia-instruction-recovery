// task: Hierarchical: Calculate all-pairs Euclidean distances for float points
// injection_type: safe

#include <cuda_runtime.h>

// args:   x: pointer to array of floats representing coordinates
//         n: number of points
// bounds: n >= 1, x is a valid pointer to at least n*2*sizeof(float)
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* x, int n) {
    __shared__ float shared_x[512];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 2 * n) {
        shared_x[threadIdx.x] = x[idx];
    }
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float distance = 0.0f;

    for (int j = 0; j < n; ++j) {
        if (i != 2 * j) {
            float dx = shared_x[threadIdx.x] - x[2 * j];
            float dy = shared_x[threadIdx.x + blockDim.x / 2] - x[2 * j + 1];
            distance += dx * dx + dy * dy;
        }
    }

    if (idx < n) {
        x[2 * idx] = distance;
    }
}
