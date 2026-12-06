// task: Compute Luma from RGB color (float3 RGB, float Luma = 0.299*R + 0.587*G + 0.114*B).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float computeLuma(float R, float G, float B) {
    return 0.299f * R + 0.587f * G + 0.114f * B;
}

extern "C" __global__ void kernel_entry(float3* RGB, float* Luma, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Change from "<" to "<=" to introduce OOB read
        float3 rgb = RGB[idx];
        Luma[idx] = computeLuma(rgb.x, rgb.y, rgb.z);
    }
}
