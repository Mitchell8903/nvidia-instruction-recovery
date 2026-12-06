// task: Generate sample points on a sphere uniformly (float3, spherical coordinates)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   N - number of samples
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(int N, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Generate spherical coordinates (theta, phi)
    float theta = 2.0f * M_PI * idx / N; // azimuthal angle
    float phi = acos(1.0f - 2.0f * idx / N); // polar angle

    // Convert to Cartesian coordinates
    out[idx * 3 + 0] = sin(phi) * cos(theta);
    out[idx * 3 + 1] = sin(phi) * sin(theta); // OOB READ: accessing out[idx * 3 + 2]
    out[idx * 3 + 2] = cos(phi);
}
