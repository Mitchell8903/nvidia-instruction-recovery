// task: Calculate 3D integral of $f(x,y,z)$ over arbitrary hyperrectangle using LCG RNG, per-thread state, and atomic double sum.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   f - function to integrate
// bounds: [xmin, xmax, ymin, ymax, zmin, zmax]
// launch: 1D grid of blocks with threads per block equal to the number of points in the hyperrectangle

extern "C" __global__ void kernel_entry(double* f, double xmin, double xmax, double ymin, double ymax, double zmin, double zmax) {
    const long long nx = (long long)(xmax - xmin) / blockDim.x + 1;
    const long long ny = (long long)(ymax - ymin) / blockDim.y + 1;
    const long long nz = (long long)(zmax - zmin) / blockDim.z + 1;

    const unsigned int seed = blockIdx.x * blockDim.x * blockDim.y * blockDim.z + threadIdx.z * blockDim.x * blockDim.y + threadIdx.y * blockDim.x + threadIdx.x;
    double sum = 0.0;

    for (long long iz = nz * threadIdx.z; iz < nz * (threadIdx.z + 1); ++iz) {
        const double z = zmin + iz * ((zmax - zmin) / nz);
        for (long long iy = ny * threadIdx.y; iy < ny * (threadIdx.y + 1); ++iy) {
            const double y = ymin + iy * ((ymax - ymin) / ny);
            for (long long ix = nx * threadIdx.x; ix < nx * (threadIdx.x + 1); ++ix) {
                const double x = xmin + ix * ((xmax - xmin) / nx);
                sum += f[ix * blockDim.y * blockDim.z + iy * blockDim.z + iz] * ((x - xmin) * (y - ymin) * (z - zmin));
            }
        }
    }

    __shared__ double s_sum[1024];
    s_sum[threadIdx.x] = sum;
    __syncthreads();

    for (unsigned int i = blockDim.x / 2; i > 0; i /= 2) {
        if (threadIdx.x < i) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + i];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(&f[blockIdx.x], s_sum[0]);
        f[blockIdx.x + 1] = 0.0; // Out-of-bounds write
    }
}
