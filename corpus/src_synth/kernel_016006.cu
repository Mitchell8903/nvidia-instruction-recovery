// task: Calculate 3D pressure work term (double).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p - pressure field (double*), x - displacement in x (float*), y - displacement in y (float*), z - displacement in z (float*), dx - grid spacing in x (float), dy - grid spacing in y (float), dz - grid spacing in z (float)
// bounds: grid size is (nx, ny, nz) and indices are within these bounds
// launch: 1D block with size at least 256

extern "C" __global__ void kernel_entry(double* p, float* x, float* y, float* z, float dx, float dy, float dz, int nx, int ny, int nz) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    const int i = static_cast<int>(idx / (ny * nz));
    const int j = static_cast<int>((idx / nz) % ny);
    const int k = static_cast<int>(idx % nz);

    // Bounds check
    if (i < 1 || i >= nx - 1 || j < 1 || j >= ny - 1 || k < 1 || k >= nz - 1) return;

    const double dx2 = dx * dx;
    const double dy2 = dy * dy;
    const double dz2 = dz * dz;

    // Out-of-bounds read
    double px = (x[idx + nx * ny + 1] - x[idx]) / dx; // dp/dx
    double py = (y[idx + nx * ny + 1] - y[idx]) / dy; // dp/dy
    double pz = (z[idx + nx * nz + 1] - z[idx]) / dz; // dp/dz

    double work = p[idx] * (px * px / dx2 + py * py / dy2 + pz * pz / dz2);

    __shared__ double shared_work[256];
    shared_work[threadIdx.x] = work;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_work[threadIdx.x] += shared_work[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        p[idx] = shared_work[0];
    }
}
