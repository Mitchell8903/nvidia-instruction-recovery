// task: Fused correlation and max pooling for cost volume (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int n, int h, int w) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= w) return;

    for (int f = 0; f < n; ++f) {
        output_data[f * w + x] = input_data[f * h * w + x]; // WAW race here
    }
}
