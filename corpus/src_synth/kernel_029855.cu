// task: 3D JFA propagation using `__shfl_sync` for warp-level neighbor exchange (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data: input float array of size [nx][ny][nz]
// bounds: nx, ny, nz are positive integers
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny, gridDim.z * blockDim.z >= nz

__device__ float jfa_propagate(float in_data, float neighbor) {
    return (in_data + neighbor) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* in_data, int nx, int ny, int nz) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x +
                          static_cast<long long>(blockIdx.y * blockDim.y + threadIdx.y) * nx +
                          static_cast<long long>(blockIdx.z * blockDim.z + threadIdx.z) * nx * ny;

    __shared__ float s_data[16];

    int warp_id = threadIdx.x / 16;
    int lane_id = threadIdx.x % 16;

    // Load data into shared memory
    if (idx < static_cast<long long>(nx * ny * nz)) {
        s_data[lane_id] = in_data[idx];
    }
    __syncthreads();

    // Warp-level neighbor exchange
    for (int offset = 8; offset > 0; offset >>= 1) {
        float neighbor = __shfl_sync(0xFFFFFFFF, s_data[lane_id + offset], lane_id);
        s_data[lane_id] = jfa_propagate(s_data[lane_id], neighbor);
    }
    __syncthreads();

    // Write back to global memory
    if (idx < static_cast<long long>(nx * ny * nz)) {
        in_data[idx] = s_data[lane_id];
    }
}
