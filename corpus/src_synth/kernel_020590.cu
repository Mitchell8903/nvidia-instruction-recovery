// task: Transform a tensor from Cartesian to spherical harmonics basis, single precision.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input tensor in Cartesian coordinates, shape (N, 3)
// bounds: N > 0, input points are not on the poles
// launch: grid size should be (1, 1), block size should be (min(N, 256), 1, 1)

__device__ float cartesian_to_spherical(float x, float y, float z) {
    float r = sqrtf(x * x + y * y + z * z);
    float theta = acosf(z / r);
    float phi = atan2f(y, x);
    return theta;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float x = input[idx * 3];
    float y = input[idx * 3 + 1];
    float z = input[idx * 3 + 2];

    // Compute spherical coordinates
    float theta = cartesian_to_spherical(x, y, z);

    output[idx] = theta;
}
