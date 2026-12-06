// task: Upsample denoised image using FSR-like spatial upscaling (float4, edge detection)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float4 edgeDetection(float4 a, float4 b) {
    return make_float4(
        abs(a.x - b.x),
        abs(a.y - b.y),
        abs(a.z - b.z),
        abs(a.w - b.w)
    );
}

extern "C" __global__ void kernel_entry(float4* input, float4* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float4 shared[2][2];
    
    const long long linearIndex = y * width + x;
    shared[0][0] = input[linearIndex];

    __syncthreads();

    // Upsample using nearest neighbor
    if (x < width && y < height) {
        output[linearIndex] = edgeDetection(input[linearIndex], input[(y+1)*width + x]); // Injected WAW race here
    }
}
