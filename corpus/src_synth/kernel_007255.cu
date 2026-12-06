// task: Update temperature field using energy equation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* temperature, float* energy, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;

    float new_temperature = temperature[idx] + energy[idx];
    __syncthreads();

    // WAW race introduced: remove the atomicAdd and make a non-atomic write
    temperature[idx] = new_temperature; // Non-atomic write instead of atomicAdd
}
