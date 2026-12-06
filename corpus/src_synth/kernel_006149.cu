// task: Solve 3D heat equation using explicit finite difference (double, 7-point stencil)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input grid, out: output grid, n: size of each dimension
// bounds: n > 0
// launch: block size (x,y,z) = (n/2+1, n/2+1, 1)
extern "C" __global__ void kernel_entry(double* in, double* out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx > 0 && idx < n - 1 && idy > 0 && idy < n - 1) {
        double sum = in[idx * n * n + idy * n + (blockIdx.z * blockDim.z + threadIdx.z)];
        sum += in[(idx + 1) * n * n + idy * n + (blockIdx.z * blockDim.z + threadIdx.z)] * (-1.0);
        sum += in[(idx - 1) * n * n + idy * n + (blockIdx.z * blockDim.z + threadIdx.z)] * (-1.0);
        sum += in[idx * n * n + (idy + 1) * n + (blockIdx.z * blockDim.z + threadIdx.z)] * (-1.0);
        sum += in[idx * n * n + (idy - 1) * n + (blockIdx.z * blockDim.z + threadIdx.z)] * (-1.0);
        sum += in[(idx + 1) * n * n + (idy + 1) * n + (blockIdx.z * blockDim.z + threadIdx.z)] * (0.5);
        sum += in[(idx - 1) * n * n + (idy + 1) * n + (blockIdx.z * blockDim.z + threadIdx.z)] * (0.5);
        sum += in[(idx + 1) * n * n + (idy - 1) * n + (blockIdx.z * blockDim.z + threadIdx.z)] * (0.5);
        sum += in[(idx - 1) * n * n + (idy - 1) * n + (blockIdx.z * blockDim.z + threadIdx.z)] * (0.5);

        out[idx * n * n + idy * n + (blockIdx.z * blockDim.z + threadIdx.z)] = sum;
    }
}
