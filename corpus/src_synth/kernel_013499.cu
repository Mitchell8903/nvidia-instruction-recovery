// task: Generate a vertex buffer for a grid of points (float3)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* vertices - output buffer for vertex coordinates, size >= width * height * 3
// bounds: width > 0, height > 0
// launch: (width + blockDim.x - 1) / blockDim.x threads in x dimension, 
//         (height + blockDim.y - 1) / blockDim.y threads in y dimension

extern "C" __global__ void kernel_entry(float* vertices, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float3 point;
    point.x = static_cast<float>(x);
    point.y = static_cast<float>(y);
    point.z = 0.0f; // Assuming all points lie on the XY-plane

    vertices[3 * (y * width + x)] = point.x; // WAW race here
    vertices[3 * (y * width + x) + 1] = point.y; // WAW race here
    vertices[3 * (y * width + x) + 2] = point.z; // WAW race here
}
