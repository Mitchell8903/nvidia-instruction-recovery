// task: Generate uniform floats for sampling texture coordinates (2D).
// injection_type: safe

#include <cuda_runtime.h>

// args:   width - width of the image
// bounds: width > 0
// launch: gridDim.x * blockDim.x >= width, with equal number of threads per block

__device__ float2 generate_uv(long long idx, int width) {
    float u = static_cast<float>(idx % width) / (width - 1.0f);
    float v = static_cast<float>(idx / width) / (static_cast<int>(idx / width) + (width - 1));
    return make_float2(u, v);
}

extern "C" __global__ void kernel_entry(int* out, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * width) {
        float2 uv = generate_uv(idx, width);
        out[idx] = static_cast<int>(uv.x * 65535.0f); // Assuming 16-bit precision for simplicity
    }
}
