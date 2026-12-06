// task: Compute local order parameter for solid-liquid interface (float, spherical harmonics average)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input float array of size N, grid stride
// bounds: N >= 1
// launch: min(256, N), 1, 1

__device__ float compute_spherical_harmonic_avg(float x, float y, float z) {
    // Dummy implementation for spherical harmonic average
    return (x * x + y * y + z * z) / 3.0f;
}

extern "C" __global__ void kernel_entry(const float* data, float* output, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) {
        return;
    }

    // Calculate spherical harmonics average for the current point
    float x = data[idx * 3];
    float y = data[idx * 3 + 1];
    float z = data[idx * 3 + 2];

    float avg = compute_spherical_harmonic_avg(x, y, z);

    // Store the result in output array
    output[idx] = avg;
}
