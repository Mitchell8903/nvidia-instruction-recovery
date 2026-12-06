// task: Generate a height map from point cloud using average value (float3 to float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - input point cloud as float3 array; width, height - dimensions of the height map; output - output height map as float array
// bounds: width and height must be positive integers; points array size should match width*height
// launch: at least one block per row with threads equal to or greater than width
extern "C" __global__ void kernel_entry(const float3* points, int width, int height, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * width + x;
    float sum = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            int nx = x + dx, ny = y + dy;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                long long nidx = ny * width + nx;
                sum += points[nidx].z;
            }
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads(); // Introduce barrier divergence

    output[idx] = sum / 9.0f; // averaging over 3x3 neighborhood
}
