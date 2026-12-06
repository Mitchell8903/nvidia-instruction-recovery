// task: Monte Carlo 3D integration (f(x,y,z)=x+y+z) using uniform floats per thread.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float f(float x, float y, float z) {
    return x + y + z;
}

extern "C" __global__ void kernel_entry(int num_samples, float *result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples - 1) return; // Remove the bounds guard

    float x = static_cast<float>(idx % 256) / 255.0f;
    float y = static_cast<float>((idx / 256) % 256) / 255.0f;
    float z = static_cast<float>((idx / (256 * 256)) % 256) / 255.0f;

    result[idx] = f(x, y, z);
}
