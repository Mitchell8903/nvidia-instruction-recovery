// task: Electron Tomography reconstruction, float, SIRT with tilt series alignment
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_input, float* d_output, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) {
        return;
    }

    // Perform SIRT reconstruction logic here
    float value = d_input[z * height * width + y * width + x];
    // Remove __syncthreads()
    d_output[z * height * width + y * width + x] = value; // WAR race introduced here
}
