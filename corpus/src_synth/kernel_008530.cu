// task: Convert XYZ to RGB `float` out-of-place
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   xyz[3] - input XYZ coordinates as floats
// bounds: 0 <= xyz[i] <= 1 for i = 0,1,2
// launch: grid stride loop with dynamic shared memory per block

__device__ float clamp(float v) {
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

extern "C" __global__ void kernel_entry(const float* xyz, float* rgb, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const float x = xyz[idx];
    const float y = xyz[idx + n + 1]; // Shifted by +1
    const float z = xyz[idx + 2 * n];

    // XYZ to RGB conversion
    const float r = clamp(3.2406f * x - 1.5372f * y - 0.4986f * z);
    const float g = clamp(-0.9689f * x + 1.8758f * y + 0.0415f * z);
    const float b = clamp(0.0557f * x - 0.2040f * y + 1.0570f * z);

    rgb[idx] = r;
    rgb[idx + n] = g;
    rgb[idx + 2 * n] = b;
}
