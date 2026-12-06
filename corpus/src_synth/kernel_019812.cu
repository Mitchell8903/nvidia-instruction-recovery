// task: Calculate gyration radius for a protein (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   positions: float4*, positions of atoms in 3D space
// bounds: positions is a valid pointer; number_of_atoms > 0
// launch: number_of_atoms is a multiple of blockDim.x

__device__ __forceinline__ float distance(float4 p1, float4 p2) {
    float dx = p1.x - p2.x;
    float dy = p1.y - p2.y;
    float dz = p1.z - p2.z;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(float4* positions, int number_of_atoms, float* result) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= number_of_atoms) {
        return;
    }

    float sum_sq_r = 0.0f;
    for (int i = 0; i <= number_of_atoms; ++i) { // Out-of-bounds read here
        sum_sq_r += distance(positions[index], positions[i]) * distance(positions[index], positions[i]);
    }

    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = (tid < 256) ? sum_sq_r : 0.0f;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[blockIdx.x] = sqrtf(shared_sum[0] / number_of_atoms);
    }
}
