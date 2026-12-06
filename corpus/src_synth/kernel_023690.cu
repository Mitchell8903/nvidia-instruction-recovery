// task: 3D explicit 7-point stencil with variable coefficients (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double *input,
    double *output,
    const double *coeffs,
    int width,
    int height,
    int depth) {
    
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 0 || x >= width || y < 0 || y >= height || z < 0 || z >= depth) {
        return;
    }

    double result = 0.0;
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            for (int k = -3; k <= 3; ++k) {
                const long long nx = x + i;
                const long long ny = y + j;
                const long long nz = z + k;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height && nz >= 0 && nz < depth) {
                    result += coeffs[(i + 3) * 7 + (j + 3)] * input[nz * width * height + ny * width + nx];
                }
            }
        }
    }

    output[z * width * height + y * width + x] = result; // Removed __syncthreads()
}
