// task: Decode depth texture to float (uint to float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* depth_data, // input depth texture data as unsigned char
    float* output_data,   // output decoded depth data as float
    int width,            // width of the depth texture
    int height            // height of the depth texture
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;
    unsigned char depth_value = depth_data[idx];

    // Decode depth value to float (assuming a simple linear mapping)
    float decoded_depth = static_cast<float>(depth_value) / 255.0f;

    // Inject WAW data race by removing the atomic write guard
    output_data[idx] = decoded_depth; // Plain non-atomic write instead of atomicAdd/atomicExch/atomicCAS
}
