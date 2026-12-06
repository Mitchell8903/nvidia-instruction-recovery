// task: Convert RGB to spectral radiance (float3 to floatN, approximation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   rgb: input RGB values as float3
// bounds: rgb components in [0, 1]
// launch: grid-stride loop over RGB values

__device__ __forceinline__ float planckian(float T) {
    const float h = 6.62607e-34f;
    const float c = 299792458.0f;
    const float k = 1.380649e-23f;
    return (2 * M_PI * h * c * c) / (T * T * T * T) *
           exp(-h * c / (k * T));
}

extern "C" __global__ void kernel_entry(float* output, const float3* rgb, int num_pixels) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pixels) return;

    const float r = rgb[idx].x;
    const float g = rgb[idx].y;
    const float b = rgb[idx].z;

    float max_val = fmaxf(r, fmaxf(g, b));
    float min_val = fminf(r, fminf(g, b));

    if (max_val == 0.0f) {
        // Black, no spectral radiance
        output[idx] = 0.0f;
        return;
    }

    float T = 5600.0f; // Approximate temperature for white light

    float Lr = planckian(T);
    float Lg = planckian(T * 1.3f); // Adjusted temperature for green
    float Lb = planckian(T / 1.3f); // Adjusted temperature for blue

    output[idx] = (Lr * r + Lg * g + Lb * b) / max_val;
}
