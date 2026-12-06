// task: Generate a fish-eye lens distortion effect for an image (RGBA float4)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   rgbaImage: input RGBA float4 image, width: image width, height: image height, focalLength: focal length for distortion
// bounds: width > 0, height > 0, focalLength > 0
// launch: [width * height] threads, 1 block

extern "C" __global__ void kernel_entry(float4* rgbaImage, int width, int height, float focalLength) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Calculate normalized coordinates
    float2 normCoord = make_float2(2.0f * x / width - 1.0f, 2.0f * y / height - 1.0f);
    float radius = sqrt(normCoord.x * normCoord.x + normCoord.y * normCoord.y);

    if (radius == 0.0f) return;

    // Apply fish-eye distortion
    float distortedRadius = atan2(radius, focalLength) * (focalLength / radius);
    float2 distortedNormCoord = make_float2(distortedRadius * normCoord.x / radius, distortedRadius * normCoord.y / radius);

    // Convert back to pixel coordinates
    int distortedX = static_cast<int>((distortedNormCoord.x + 1.0f) * width / 2.0f);
    int distortedY = static_cast<int>((distortedNormCoord.y + 1.0f) * height / 2.0f);

    // Bounds check for output image
    if (distortedX >= 0 && distortedX < width && distortedY >= 0 && distortedY < height) {
        rgbaImage[y * width + x] = rgbaImage[distortedY * width + distortedX + 1];  // Injected out-of-bounds read
    }
}
