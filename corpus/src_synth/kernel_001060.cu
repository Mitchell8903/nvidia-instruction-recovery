// task: Batching input image preprocessing (mean subtraction, scale), float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inData - input image data, outData - output image data, mean - per-channel mean values, scale - per-channel scale values, width - image width, height - image height, channels - number of color channels
// bounds: width > 0, height > 0, channels > 0
// launch: grid-stride loop over the entire input and output images

extern "C" __global__ void kernel_entry(
    const float* inData,
    float* outData,
    const float* mean,
    const float* scale,
    int width,
    int height,
    int channels
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long offset = idx % (width * height);
    int channel = idx / (width * height);

    if (offset < width * height && channel < channels) {
        float pixelValue = inData[offset * channels + channel];
        outData[offset * channels + channel] = (pixelValue - mean[channel]) * scale[channel];  // Removed __syncthreads() here
    }
}
