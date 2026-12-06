// task: Interpolate `double` sea surface salinity to a new grid.
// injection_type: safe

#include <cuda_runtime.h>

// args:   inputSalinity: double* - Input array of sea surface salinity values.
// bounds: inputSalinity is assumed to be at least (nx * ny) elements long.
// launch: The grid and block sizes should be chosen such that each thread processes a single output element.

__device__ __forceinline__ double bilinearInterpolation(double x, double y, double x1, double y1, double v11, double v12, double v21, double v22) {
    double wx = x - x1;
    double wy = y - y1;
    return (1.0 - wx) * ((1.0 - wy) * v11 + wy * v12) + wx * ((1.0 - wy) * v21 + wy * v22);
}

extern "C" __global__ void kernel_entry(double* outputSalinity, const double* inputSalinity, int nx, int ny, double dx, double dy, double x0, double y0) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny) return;

    int xi = idx % nx;
    int yi = idx / nx;
    double px = x0 + xi * dx;
    double py = y0 + yi * dy;

    int ix1 = (int)(px / dx);
    int iy1 = (int)(py / dy);
    int ix2 = min(ix1 + 1, nx - 1);
    int iy2 = min(iy1 + 1, ny - 1);

    double v11 = inputSalinity[iy1 * nx + ix1];
    double v12 = inputSalinity[iy1 * nx + ix2];
    double v21 = inputSalinity[iy2 * nx + ix1];
    double v22 = inputSalinity[iy2 * nx + ix2];

    outputSalinity[idx] = bilinearInterpolation(px, py, ix1 * dx, iy1 * dy, v11, v12, v21, v22);
}
