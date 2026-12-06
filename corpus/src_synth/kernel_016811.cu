// task: Determine 2D Wireworld next state for int8 cells with Moore neighborhood and zero boundaries, with texture memory lookup.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int8_t* __restrict__ grid, 
    int8_t* __restrict__ nextGrid,
    int width, 
    int height, 
    cudaTextureObject_t texture) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x < 0 || x >= width || y < 0 || y >= height) {
        return;
    }

    // Texture coordinates
    float u = static_cast<float>(x) / width;
    float v = static_cast<float>(y) / height;

    // Read cell state from texture memory
    int8_t currentState = tex2D<int8_t>(texture, u, v);

    // Calculate Moore neighborhood sum
    long long neighborhoodSum = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;

            int nx = x + i;
            int ny = y + j;

            // Bounds check for neighborhood
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                int8_t neighborState = tex2D<int8_t>(texture, static_cast<float>(nx) / width, static_cast<float>(ny) / height);
                neighborhoodSum += static_cast<long long>(neighborState);
            }
        }
    }

    // Determine next state based on Wireworld rules
    if (currentState == 1) {
        nextGrid[y * width + x] = (neighborhoodSum == 2 || neighborhoodSum == 3) ? 2 : 0;
    } else if (currentState == 2) {
        nextGrid[y * width + x] = 1;
    } else {
        nextGrid[y * width + x] = currentState;
    }
}
