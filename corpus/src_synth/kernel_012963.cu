// task: Fill 2D float matrix with linearly increasing values
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float linear_interpolate(float start, float end, int idx) {
    return start + (end - start) * ((float)idx / 1024.0f);
}

extern "C" __global__ void kernel_entry(
    float* output,
    int width,
    int height
) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        long long idx = static_cast<long long>(row) * width + col;
        output[idx] = linear_interpolate(0.0f, 1.0f, static_cast<int>(idx + 1)); // oob read
    }
}
