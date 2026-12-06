// task: Compute a wavelet transform for a 2D image (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_image: input 2D float array
// bounds: input_image is accessible with bounds [0, width*height-1]
// launch: gridDim.x * blockDim.x >= width and gridDim.y * blockDim.y >= height

__device__ float wavelet_transform(float a, float b) {
    return 0.5f * (a + b);
}

extern "C" __global__ void kernel_entry(
    const float* input_image,
    float* output_image,
    int width,
    int height
) {
    long long idx = blockIdx.y * blockDim.y * gridDim.x * blockDim.x + 
                    blockIdx.x * blockDim.x + 
                    threadIdx.y * blockDim.x + 
                    threadIdx.x;

    if (idx >= width * height) return;

    float val = input_image[idx];
    output_image[idx] = wavelet_transform(val, val);
}
