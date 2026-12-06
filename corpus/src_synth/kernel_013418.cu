// task: Compute a depth of field effect on an image (RGBA float4, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float4* output, float4* input, float focusDist, float aperture, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float4 pixel = input[y * width + x];
    float distance = pixel.w; // Assuming the depth is in the w component of the RGBA vector

    float focusRange = aperture / (distance - focusDist);
    float focalPlaneFactor = 1.0f - focusRange;

    output[y * width + x] = make_float4(
        pixel.x * focalPlaneFactor,
        pixel.y * focalPlaneFactor,
        pixel.z * focalPlaneFactor,
        pixel.w
    );
}
