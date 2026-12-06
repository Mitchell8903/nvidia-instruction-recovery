// task: SART forward projection, float, with pixel-wise weighting from a confidence map
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_output: output volume pointer (float*), size [nz * ny * nx]
//         d_input:  input image pointer (float*), size [nz * ny * nx]
//         d_weights:confidence map pointer (float*), size [nz * ny * nx]
// bounds: nz * ny * nx > 0
// launch: grid-stride loop, each thread processes one voxel

__device__ float clamp(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

extern "C" __global__ void kernel_entry(float* d_output, const float* d_input, const float* d_weights, int nz, int ny, int nx) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= nx || y >= ny || z >= nz) return;

    long long idx = z * nx * ny + y * nx + x;
    d_output[idx] = d_input[idx] * d_weights[idx]; // Remove __syncthreads() here
}
