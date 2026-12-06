// task: Evaluate anisotropic volumetric scattering phase function (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    // Example anisotropic volumetric scattering phase function
    float theta = acosf(input[x]);
    float phi = atan2f(input[y], input[z]);
    float phase_function = cosf(theta) * expf(-0.5f * (theta * theta + phi * phi));

    output[x] = phase_function; // Vulnerability: out-of-bounds write
}
