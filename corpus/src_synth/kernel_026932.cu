// task: Embed watermark into image using cepstral domain modification for `float` data.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float cepstral_transform(float pixel, float* filter) {
    float sum = 0.0f;
    for (int i = 0; i < 32; ++i) {
        sum += pixel * filter[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* in_image, float* out_image, float* watermark, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int index = y * width + x;
        out_image[index] = cepstral_transform(in_image[index], watermark); // Removed __syncthreads()
    }
}
