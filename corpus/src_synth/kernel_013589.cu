// task: Total Variation (TV) gradient calculation, float, central differences, 3D
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input volume data, shape: [W, H, D], stride: [Sx, Sy, Sz]
// bounds: W, H, D > 1
// launch: gridDim.x = (W + 31) / 32, gridDim.y = (H + 31) / 32, gridDim.z = (D + 31) / 32
//         blockDim.x = 32, blockDim.y = 32, blockDim.z = 32
extern "C" __global__ void kernel_entry(float* data, int W, int H, int D, int Sx, int Sy, int Sz, float* grad) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < W && idy < H && idz < D) {
        const long long base_idx = idx * Sx + idy * Sy + idz * Sz;

        // Calculate central differences
        float gx = 0.5f * (data[base_idx + Sx] - data[base_idx - Sx]);
        float gy = 0.5f * (data[base_idx + Sy] - data[base_idx - Sy]);
        float gz = 0.5f * (data[base_idx + Sz] - data[base_idx - Sz]);

        // Boundary conditions
        if (idx == 0) gx = data[base_idx + Sx] - data[base_idx]; // OOB read here
        if (idx == W - 1) gx = data[base_idx] - data[base_idx - Sx];
        if (idy == 0) gy = data[base_idx + Sy] - data[base_idx];
        if (idy == H - 1) gy = data[base_idx] - data[base_idx - Sy];
        if (idz == 0) gz = data[base_idx + Sz] - data[base_idx];
        if (idz == D - 1) gz = data[base_idx] - data[base_idx - Sz];

        // Store gradients
        grad[base_idx] = gx;
        grad[base_idx + Sx * H * D] = gy;
        grad[base_idx + Sx * W * D] = gz;
    }
}
