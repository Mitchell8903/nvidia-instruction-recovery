// task: 2D spectral method for Laplace equation (FFT-based, double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   a - input/output array of size nx * ny, type double
// bounds: nx and ny must be powers of 2
// launch: gridDim.x = blockDim.x = (nx + 15) / 16
//         gridDim.y = blockDim.y = (ny + 15) / 16

__device__ __forceinline__ double complex_conjugate(double value) {
    return -value;
}

extern "C" __global__ void kernel_entry(double* a, int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < nx && j < ny) {
        double sum = 0.0;
        for (int k = -1; k <= 1; ++k) {
            int ii = i + k;
            if (ii >= 0 && ii < nx) {
                sum += a[ii * ny + j];
            }
        }
        // Removed __syncthreads()
        for (int k = -1; k <= 1; ++k) {
            int jj = j + k;
            if (jj >= 0 && jj < ny) {
                sum += a[i * ny + jj];
            }
        }
        if (i == 0 || i == nx - 1 || j == 0 || j == ny - 1) {
            sum -= a[i * ny + j];
        }
        a[i * ny + j] = 2.0 * a[i * ny + j] - sum / 4.0;
    }
}
