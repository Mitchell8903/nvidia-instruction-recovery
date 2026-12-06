// task: Calculate 3D integral of $f(x,y,z)$ over arbitrary hyperrectangle using LCG RNG, per-thread state, and atomic double sum, applying Jacobian.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   f - function to integrate, dx - grid spacing in x, dy - grid spacing in y, dz - grid spacing in z,
// bounds: [0, N-1] for all dimensions, where N is the number of grid points in each dimension.
// launch: gridDim.x * blockDim.x must be at least N

extern "C" __global__ void kernel_entry(
    double* f, char* dx, char* dy, char* dz,
    long long N, long long M, long long K,
    double* result
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= N) return;

    __shared__ double shared_result[32];
    shared_result[threadIdx.x] = 0.0;
    __syncthreads();

    if (x < N) {
        for (long long y = 0; y < M; ++y) {
            for (long long z = 0; z < K; ++z) {
                double fx = x * dx[x];
                double fy = y * dy[y];
                double fz = z * dz[z];
                double value = f[(x * M + y) * K + z] * (dx[x] * dy[y] * dz[z]);
                atomicAdd(&shared_result[threadIdx.x], value);
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        double sum = 0.0;
        for (int i = 0; i < blockDim.x; ++i) {
            sum += shared_result[i];
        }
        atomicAdd(result, sum);
    }
}
