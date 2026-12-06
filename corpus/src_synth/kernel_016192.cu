// task: In-place update of 3D ocean heat content (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   ocean: pointer to 3D float array representing ocean heat content, dimensions: width x height x depth
// bounds: width > 0, height > 0, depth > 0, grid size multiple of block size (1,1,1)
// launch: 1d grid with number of blocks equal to depth

extern "C" __global__ void kernel_entry(float* ocean, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return; // Bounds check for 2D spatial coordinates

    __shared__ float shared_ocean[16][16];
    
    // Load data into shared memory
    int index = y * width + x;
    shared_ocean[threadIdx.y][threadIdx.x] = ocean[index];

    // Perform in-place update (example: increment by 0.1)
    if (blockIdx.z > 0) { // Ensure we are not at the first depth layer
        int prev_index = index - width * height;
        float prev_value = shared_ocean[threadIdx.y][threadIdx.x];
        float new_value = prev_value + 0.1f;
        ocean[index] = new_value;
    }

    // Remove the syncthreads() to introduce a race condition
}
