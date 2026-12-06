// task: Estimate affine transformation (3-point, float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float *points_src,
    const float *points_dst,
    const float *weights,
    float *transformation,
    int num_points) {
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    __shared__ float shared_points[3];
    shared_points[threadIdx.x] = points_src[idx];
    __syncthreads();

    // Estimate the affine transformation using 3-point method
    for (int i = 0; i < 3; ++i) {
        if (idx == i) {
            transformation[i * 2]     = shared_points[0];
            transformation[i * 2 + 1] = shared_points[1]; // Out-of-bounds write here
        }
    }

    __syncthreads();

    // Broadcast the transformation to other threads
    for (int j = 0; j < 3; ++j) {
        if (threadIdx.x == 0) {
            for (int k = 0; k < 2; ++k) {
                transformation[j * 2 + k] = shared_points[k];
            }
        }
        __syncthreads();
    }

    // Store the result
    if (idx == 0) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 2; ++k) {
                transformation[j * 2 + k] = shared_points[k];
            }
        }
    }
}
