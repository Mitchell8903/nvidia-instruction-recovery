// task: Apply a per-channel scaling factor to feature maps (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,  // [in] Pointer to the input feature map data
    float* scale_factors,  // [in] Pointer to the per-channel scaling factors
    float* output,  // [out] Pointer to the output feature map data
    int channels,   // Number of channels in the feature map
    int height,     // Height of the feature map
    int width       // Width of the feature map
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(channels * height * width)) return;

    int channel = idx / (height * width);
    int pixel_idx = idx % (height * width);

    output[idx] = input[idx];  // WAW race introduced here
}
