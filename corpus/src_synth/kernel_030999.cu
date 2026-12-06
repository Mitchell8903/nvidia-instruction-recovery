// task: RTM time step for forward propagation, acoustic 3D, single precision, shared memory
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int nx, int ny, int nz) {
    const long long idx = (blockIdx.x * blockDim.x + threadIdx.x) + ((long long)blockIdx.y * blockDim.y + threadIdx.y) * nx + ((long long)blockIdx.z * blockDim.z + threadIdx.z) * nx * ny;

    if (idx < nx * ny * nz) {
        const float val = input[idx];
        output[idx] = val * 0.5f; // Simulate RTM time step
    }
}
