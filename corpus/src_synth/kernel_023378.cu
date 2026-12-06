// task: Simpson's 1/3 Rule for float semicircle top half (sqrt(1-x^2)) with shared memory reduction with loop unrolling
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *output, float x_start, float x_end, int num_points
// bounds: num_points must be a multiple of 8
// launch: gridDim.x * blockDim.x should be greater than or equal to num_points

__device__ __forceinline__ float simpson_rule(float x1, float y1, float x2, float y2, float x3, float y3) {
    return (x2 - x1) / 6.0f * (y1 + 4.0f * y2 + y3);
}

extern "C" __global__ void kernel_entry(float *output, float x_start, float x_end, int num_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    extern __shared__ float shared[];

    const int stride = 8;
    float x1, y1, x2, y2, x3, y3;

    x1 = x_start + idx * ((x_end - x_start) / num_points);
    y1 = sqrt(1.0f - x1 * x1);

    if (idx < num_points - 1) {
        x2 = x_start + (idx + 1) * ((x_end - x_start) / num_points);
        y2 = sqrt(1.0f - x2 * x2);
    } else {
        y2 = 0.0f;
    }

    if (idx < num_points - 2) {
        x3 = x_start + (idx + 2) * ((x_end - x_start) / num_points);
        y3 = sqrt(1.0f - x3 * x3);
    } else {
        y3 = 0.0f;
    }

    shared[threadIdx.x] = simpson_rule(x1, y1, x2, y2, x3, y3);

    if (threadIdx.x % 2 == 0) { // Introduce divergence
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] += shared[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = shared[0];
    }
}
