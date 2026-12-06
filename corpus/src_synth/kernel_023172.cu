// task: 2D Trapezoidal Rule for float cosine product (cos(x)*cos(y)) on a grid with shared memory reduction with explicit L1 cache hints
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ float cos_cache(float x) {
    return __ldca(&x);
}

extern "C" __global__ void kernel_entry(
    const float* x, const float* y, float* output,
    int width, int height) {
    
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    __shared__ float shared_cache[128];

    int cache_idx = threadIdx.x & 127; // Cache line size
    float local_sum = 0.0f;

    for (int i = row; i < height; i += blockDim.y * gridDim.y) {
        for (int j = col; j < width; j += blockDim.x * gridDim.x) {
            float x_val = cos_cache(x[i * width + j]);
            float y_val = cos_cache(y[j]);
            local_sum += x_val * y_val;
        }
    }

    shared_cache[cache_idx] = local_sum;
    // Removed __syncthreads()

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_cache[cache_idx] += shared_cache[cache_idx + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[row * width + col] = shared_cache[0];
    }
}
