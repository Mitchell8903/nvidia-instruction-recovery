// task: Motion vector scaling for different reference frame resolutions (int16)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   motion_vectors: input motion vectors of type int16_t with dimensions [height][width*2]
// bounds: height >= 1, width >= 1
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = height, blockDim.x, blockDim.y arbitrary

__device__ __forceinline__ float toFloat(int16_t value) {
    return static_cast<float>(value);
}

extern "C" __global__ void kernel_entry(int16_t* motion_vectors, int width, int height, float scale_factor) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x + blockIdx.y * blockDim.x * width;
    if (index >= height * width) return;

    const int x = index % width;
    const int y = index / width;

    // Inject out-of-bounds read
    const float scaled_x = toFloat(motion_vectors[y * width * 2 + x * 2] * scale_factor);
    const float scaled_y = toFloat(motion_vectors[y * width * 2 + x * 2 + 1] * scale_factor);

    motion_vectors[y * width * 2 + x * 2] = __float2int_rn(scaled_x);
    motion_vectors[y * width * 2 + x * 2 + 1] = __float2int_rn(scaled_y);
}
