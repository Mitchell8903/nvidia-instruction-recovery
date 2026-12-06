// task: Fused HS iteration using image and flow texture memory (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inImage: input image data as float pointers
//         inFlow:  input flow data as float pointers
//         outData: output data as float pointer
// bounds: inImage and inFlow are assumed to be of the same dimensions, and both are at least (width * height) elements long.
// launch: Grid size should be (width / blockDim.x + 1), Block size should be (blockDim.x, 1, 1)

extern "C" __global__ void kernel_entry(float* inImage, float* inFlow, float* outData, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    for (int y = 0; y < height; ++y) {
        long long idx = static_cast<long long>(y) * width + x;
        float* imagePtr = inImage + idx;
        float* flowPtr = inFlow + idx;

        // Perform HS iteration
        float u = flowPtr[0];
        float v = flowPtr[1];
        long long newIndex = idx + static_cast<long long>(u) * width + v;

        if (newIndex >= 0 && newIndex < width * height) {
            outData[idx] = imagePtr[newIndex];
        } else {
            outData[idx] = 0.0f; // Clamp to zero if outside bounds
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads();
}
