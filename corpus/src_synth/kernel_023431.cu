// task: 2D Trapezoidal Rule for float cosine product (cos(x)*cos(y)) on a grid with shared memory reduction with explicit L1 cache hints
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x_start, y_start, dx, dy, width, height - bounds assumptions
// launch: (width+255)/256 * (height+255)/256

__device__ float trapezoidal_rule(float x, float y) {
    return cos(x) * cos(y);
}

extern "C" __global__ void kernel_entry(
    float* result, 
    float x_start, float dx, float dy, int width, int height
) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    __shared__ float shared[16][16];
    float local_result = 0.0f;

    long long x_idx = static_cast<long long>(bx * blockDim.x + tx) - 1;
    long long y_idx = static_cast<long long>(by * blockDim.y + ty) - 1;

    if (x_idx >= width || y_idx >= height) {
        local_result = 0.0f;
    } else {
        x_idx *= dx;
        y_idx *= dy;
        local_result = trapezoidal_rule(x_start + static_cast<float>(x_idx), x_start + static_cast<float>(y_idx));
    }

    shared[ty][tx] = local_result;

    for (int s = 16 >> 1; s > 0; s >>= 1) {
        if (ty < s && tx < s) {
            shared[ty][tx] += shared[ty + s][tx];
            shared[ty][tx] += shared[ty][tx + s];
        }
        __syncthreads();
    }

    if (ty == 0 && tx == 0) {
        atomicAdd(result, shared[0][0]);
    }
}
