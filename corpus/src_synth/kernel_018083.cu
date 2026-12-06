// task: Hysteresis thresholding for Canny edges (float32, atomic writes, cooperative groups for propagation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input image, out: output image, hysteresis_low: lower threshold, hysteresis_high: higher threshold
// bounds: width x height of the image
// launch: 1D grid with blockDim.x threads per block

__device__ bool isEdge(float val, float low, float high) {
    return (val > low && val < high);
}

extern "C" __global__ void kernel_entry(const float* in, float* out, float hysteresis_low, float hysteresis_high, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width * height) return;

    int idx = static_cast<int>(x);
    float pixel_value = in[idx];

    if (!isEdge(pixel_value, hysteresis_low, hysteresis_high)) {
        out[idx] = 0.0f;
    } else {
        bool isStrong = (pixel_value > hysteresis_high);
        out[idx] = isStrong ? 1.0f : -1.0f;
    }

    __syncthreads();
}
