// task: Hard thresholding of 3D wavelet coefficients (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: float* - Input 3D wavelet coefficients array
// bounds: input is a 3D array with dimensions [nx][ny][nz]
// launch: <launch contract>

__device__ void hard_threshold(float& coeff, const float threshold) {
    if (coeff < -threshold || coeff > threshold) return;
    coeff = 0.0f;
}

extern "C" __global__ void kernel_entry(float* input, int nx, int ny, int nz, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(nx) * ny * nz) return;

    int x = idx % nx;
    int y = (idx / nx) % ny;
    int z = idx / (nx * ny);

    hard_threshold(input[idx], threshold);
}
