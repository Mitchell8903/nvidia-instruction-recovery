// task: CEM convert Cartesian to Spherical coordinates (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float cartesian_to_spherical_radius(float x, float y, float z) {
    return sqrt(x * x + y * y + z * z);
}

__device__ float cartesian_to_spherical_phi(float x, float y) {
    if (x == 0.0f && y == 0.0f) return 0.0f;
    return atan2(y, x);
}

__device__ float cartesian_to_spherical_theta(float z, float radius) {
    if (radius == 0.0f) return 0.0f;
    return acos(z / radius);
}

extern "C" __global__ void kernel_entry(
    float* x,
    float* y,
    float* z,
    float* r,
    float* phi,
    float* theta,
    int N
) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= N) return;

    __shared__ float sh_x, sh_y, sh_z, sh_r, sh_phi, sh_theta;

    sh_x = x[i];
    sh_y = y[i];
    sh_z = z[i];

    // WAW race introduced here: multiple threads can write to the same address without coordination
    r[i] = cartesian_to_spherical_radius(sh_x, sh_y, sh_z);
    phi[i] = cartesian_to_spherical_phi(sh_x, sh_y);
    theta[i] = cartesian_to_spherical_theta(sh_z, sh_r);

    __syncthreads();

    r[i] = sh_r;
    phi[i] = sh_phi;
    theta[i] = sh_theta;
}
