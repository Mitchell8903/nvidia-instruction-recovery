// task: Generate a cryptographic hash of the watermark and embed it as a digital signature (`float` data).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   watermark: input watermarked image (float*), width: int, height: int, signature: output digital signature (float*)
// bounds: width > 0, height > 0, signature is a valid pointer with at least sizeof(float) bytes allocated
// launch: grid stride loop over the image

extern "C" __global__ void kernel_entry(const float* watermark, int width, int height, float* signature) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long index = static_cast<long long>(y) * width + x;
        // Compute a simple hash using the pixel value
        signature[0] += watermark[index];
    }

    // Introduce WAR data race by removing __syncthreads()
}
