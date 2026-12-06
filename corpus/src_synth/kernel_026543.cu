// task: Calculate 2D integral of $f(x,y)=\sin(x)\cos(y)$ using PCG32 RNG, per-block shared state, and shared memory float reduction, with `__vsetlesf`.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int width, int height, float *output) {
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_data[32][32];
    float local_sum = 0.0f;

    for (unsigned int yi = y; yi < height; yi += blockDim.y) {
        for (unsigned int xi = x; xi <= width; xi += blockDim.x) { // Out-of-bounds write
            float x_val = static_cast<float>(xi);
            float y_val = static_cast<float>(yi);
            local_sum += sinf(x_val) * cosf(y_val);
        }
    }

    shared_data[threadIdx.y][threadIdx.x] = local_sum;
    __syncthreads();

    // Reduction within each block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.y][threadIdx.x] += shared_data[threadIdx.y][threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        output[blockIdx.y * blockDim.y + threadIdx.y] = shared_data[threadIdx.y][0];
    }
}
