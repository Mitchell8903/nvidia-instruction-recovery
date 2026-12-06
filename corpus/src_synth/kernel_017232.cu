// task: Apply pressure and tension in a 2D grid-based fluid simulation (float height_field_texture, float pressure_texture)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* height_field_texture, float* pressure_texture) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int width = gridDim.x * blockDim.x;

    if (idx >= width * gridDim.y) return; // bounds check

    __shared__ float shared_height[16][16];
    int tx = threadIdx.x % 16;
    int ty = threadIdx.y % 16;

    int x = idx / width + blockIdx.x;
    int y = idx % width + blockIdx.y;

    // load to shared memory
    if (x >= 0 && x < width && y >= 0 && y < gridDim.y) {
        shared_height[ty][tx] = height_field_texture[y * width + x];
    } else {
        shared_height[ty][tx] = 0.0f; // boundary condition
    }

    // apply pressure and tension (simplified example)
    float pressure = 0.0f;
    if (x > 0 && y > 0 && x < width - 1 && y < gridDim.y - 1) {
        pressure = shared_height[ty][tx] - 
                   (shared_height[ty-1][tx] + shared_height[ty+1][tx] + 
                    shared_height[ty][tx-1] + shared_height[ty][tx+1]) * 0.25f;
    }

    // write back to global memory
    if (x >= 0 && x < width && y >= 0 && y < gridDim.y) {
        pressure_texture[y * width + x] = pressure; // removed __syncthreads()
    }
}
