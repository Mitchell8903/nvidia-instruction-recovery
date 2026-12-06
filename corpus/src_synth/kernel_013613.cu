// task: PET/SPECT scatter correction estimation, float, single scatter simulation
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float value = input[y * width + x];
    float corrected_value = 0.0f;

    // Example scatter correction logic
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            int nx = x + dx;
            int ny = y + dy;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                output[ny * width + nx] = input[ny * width + nx]; // WAW race
            }
        }
    }

    //output[y * width + x] = corrected_value; // Uncommenting this line would remove the WAW race but change the logic
}
