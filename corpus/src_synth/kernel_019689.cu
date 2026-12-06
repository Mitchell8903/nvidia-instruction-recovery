// task: Normalize a 3D vector (float3).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float normalize(float x, float y, float z) {
    float len = sqrtf(x * x + y * y + z * z);
    return len > 0 ? 1 / len : 0;
}

extern "C" __global__ void kernel_entry(float* out, const float* in, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = in[idx * 3];
        float y = in[idx * 3 + 1];
        float z = in[idx * 3 + 2];
        float len = normalize(x, y, z);
        out[idx * 3] = x * len; // Intentional oob_write here
        out[idx * 3 + 1] = y * len;
        out[idx * 3 + 2] = z * len;
    }
}
