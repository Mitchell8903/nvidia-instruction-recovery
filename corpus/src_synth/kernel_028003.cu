// task: Stereo imager (float, mid-side processing for width control)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* mid, float* side, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float mid_shared[32];
    __shared__ float side_shared[32];

    int idx = y * width + x;
    mid_shared[threadIdx.x] = mid[idx];
    // Removed the syncthreads here to introduce race

    if (threadIdx.x == 0) {
        output[idx] = mid_shared[0] - side_shared[0]; // Mid-side processing for width control
    }
}
