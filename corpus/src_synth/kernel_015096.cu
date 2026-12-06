// task: Generate random numbers for detector efficiency (half)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const float random_value = __sinf(x * y * 0.01f);
    // Remove the syncthreads here to introduce a WAR data race
    output[y * width + x] = random_value; // This write phase should be after the read phase
}
