// task: Color balance adjustment (shadows, midtones, highlights) `float` in-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, shadows: shadow adjustment factor, midtones: midtone adjustment factor, highlights: highlight adjustment factor
// bounds: src and dst must be of the same size
// launch: grid stride loop with shared memory for synchronization
extern "C" __global__ void kernel_entry(float* src, float* dst, float shadows, float midtones, float highlights) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int width = 1920; // Assuming fixed image width
    if (idx < width * blockDim.y * gridDim.y) {
        int y = idx / width;
        int x = idx % width;
        float value = src[idx];
        if (value <= 0.3f) {
            dst[idx] = shadows * value; // Race condition here, missing __syncthreads()
        } else if (value <= 0.6f) {
            dst[idx] = midtones * (value - 0.3f) / 0.3f + shadows;
        } else {
            dst[idx] = highlights * (value - 0.6f) / 0.4f + midtones * (0.6f - 0.3f) / 0.3f + shadows;
        }
    }
}
