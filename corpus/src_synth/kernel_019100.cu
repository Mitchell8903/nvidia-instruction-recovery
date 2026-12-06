// task: Convert float flow to RGB visualization (float u,v to uint8 RGB)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* flow_u, float* flow_v, unsigned char* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_u[16], shared_v[16];
    
    // Load data into shared memory
    const int tile_x = x / 16, tile_y = y / 16;
    const int tx = threadIdx.x % 16, ty = threadIdx.y % 16;
    if (tx < 16 && ty < 16) {
        shared_u[ty * 16 + tx] = flow_u[(y + ty) * width + x + tx];
        shared_v[ty * 16 + tx] = flow_v[(y + ty) * width + x + tx];
    }
    
    // Move the syncthreads here to introduce a RAW race
    __syncthreads();

    // Convert flow to RGB
    float u = shared_u[ty * 16 + tx];
    float v = shared_v[ty * 16 + tx];

    float r, g, b;
    if (u > 0) {
        r = (u - 2.0f) / 4.0f * 255.0f;
        g = 0.0f;
        b = (v + 2.0f) / 4.0f * 255.0f;
    } else if (u < 0) {
        r = (u + 2.0f) / 4.0f * 255.0f;
        g = (v - 2.0f) / 4.0f * 255.0f;
        b = 0.0f;
    } else {
        r = v > 0 ? 255.0f : 0.0f;
        g = 0.0f;
        b = v < 0 ? 255.0f : 0.0f;
    }

    // Clamp to valid range
    r = fmax(0.0f, fmin(255.0f, r));
    g = fmax(0.0f, fmin(255.0f, g));
    b = fmax(0.0f, fmin(255.0f, b));

    // Write output
    const int index = (y * width + x) * 3;
    output[index] = (unsigned char)r;
    output[index + 1] = (unsigned char)g;
    output[index + 2] = (unsigned char)b;
}
