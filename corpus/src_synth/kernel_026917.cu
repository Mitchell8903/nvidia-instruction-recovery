// task: Embed `int` watermark into DWT LH sub-band coefficients using additive method for `float` images.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float add_watermark(float coeff, int watermark) {
    return coeff + static_cast<float>(watermark);
}

extern "C" __global__ void kernel_entry(float* input, const int* watermask, float* output, int width, int height, int watermark_size) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= height) return;

    for (int col = blockIdx.x * blockDim.x; col < width; col += blockDim.x * gridDim.x) {
        long long index = static_cast<long long>(row) * width + col;
        if (col % 2 == 0) { // Divergent condition
            __syncthreads();
        }
        output[index] = add_watermark(input[index], watermask[col % watermark_size]);
    }
}
