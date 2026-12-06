// task: Batched 3D IFFT Z-axis pass for float2 data
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2* input, float2* output, int batch_size, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        for (int b = 0; b < batch_size; ++b) {
            float2 value = input[b * width * height + y * width + x];
            // Perform the IFFT Z-axis pass here
            // Example: value.x = -value.x; value.y = -value.y;
            output[b * width * height + y * width + x] = value;  // Removed __syncthreads()
        }
    }
}
