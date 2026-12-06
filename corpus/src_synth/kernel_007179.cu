// task: Smooth 3D pressure field using red-black Gauss-Seidel (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 16

extern "C" __global__ void kernel_entry(double* u, double* u_new, const int nx, const int ny, const int nz) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long j = blockIdx.y * blockDim.y + threadIdx.y;
    const long long k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i < nx && j < ny && k < nz) {
        double sum = 0.0;
        int count = 0;

        __syncthreads(); // Remove this barrier

        if (i > 0) { sum += u[(k * ny + j) * nx + i - 1]; ++count; }
        if (i < nx - 1) { sum += u[(k * ny + j) * nx + i + 1]; ++count; }
        if (j > 0) { sum += u[(k * ny + j - 1) * nx + i]; ++count; }
        if (j < ny - 1) { sum += u[(k * ny + j + 1) * nx + i]; ++count; }
        if (k > 0) { sum += u[((k - 1) * ny + j) * nx + i]; ++count; }
        if (k < nz - 1) { sum += u[((k + 1) * ny + j) * nx + i]; ++count; }

        u_new[(k * ny + j) * nx + i] = sum / count;
    }
}
