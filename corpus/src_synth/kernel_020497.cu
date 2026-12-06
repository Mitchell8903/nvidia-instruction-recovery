// task: Store precomputed grid point coordinates and weights in texture memory for fast access, float.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* coordinates, const float* weights, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float x = coordinates[idx * 3];
    float y = coordinates[idx * 3 + 1];
    float z = coordinates[idx * 3 + 2];

    __shared__ float shared_coords[3 * 8]; // Assuming block size <= 8 for simplicity
    __shared__ float shared_weights[8];

    int tid = threadIdx.x;
    if (tid < 8) {
        shared_coords[tid * 3] = x;
        shared_coords[tid * 3 + 1] = y;
        shared_coords[tid * 3 + 2] = z;
        shared_weights[tid] = weights[idx];
    }
    __syncthreads();

    float result = 0.0f;
    for (int i = 0; i < 8; ++i) {
        float dx = x - shared_coords[i * 3];
        float dy = y - shared_coords[i * 3 + 1];
        float dz = z - shared_coords[i * 3 + 2];
        result += shared_weights[i] * (dx * dx + dy * dy + dz * dz);
    }

    output[idx + 1] = result; // Out-of-bounds write
}
