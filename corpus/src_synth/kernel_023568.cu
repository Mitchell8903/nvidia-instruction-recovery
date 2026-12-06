// task: Multigrid V-cycle prolongation operator (bilinear interpolation, double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src[dst]: input array of doubles, output array of doubles
// bounds: src has dimensions nx x ny, dst has dimensions 2*nx x 2*ny
// launch: (2*nx+1) x (2*ny+1) threads per block
extern "C" __global__ void kernel_entry(double *dst, const double *src, int nx, int ny) {
    long long ix = blockIdx.x * blockDim.x + threadIdx.x;
    long long iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < 2*nx && iy < 2*ny) {
        long long sx = ix / 2;
        long long sy = iy / 2;
        double v00 = src[sy * nx + sx];
        double v10 = src[(sy + 1) * nx + sx];
        double v01 = src[sy * nx + sx + 1];
        double v11 = src[(sy + 1) * nx + sx + 1];

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        dst[iy * (2*nx) + ix] = 0.25 * (v00 + v10 + v01 + v11);
    }
}
