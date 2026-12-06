// task: Compute topological susceptibility from lattice fields (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   field: double* - input lattice field
// bounds: field is 3D grid with dimensions LxLxL, indices i, j, k are in [0, L-1]
// launch: gridDim.x * blockDim.x == L, gridDim.y * blockDim.y == L, gridDim.z * blockDim.z == L

__device__ double compute_correlation(double* field, int L, int i, int j, int k, int dx, int dy, int dz) {
    int ni = (i + dx + L) % L;
    int nj = (j + dy + L) % L;
    int nk = (k + dz + L) % L;
    return field[ni * L * L + nj * L + nk] * field[i * L * L + j * L + k];
}

extern "C" __global__ void kernel_entry(double* field, double* result, int L) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= L || j >= L || k >= L) return;

    double susceptibility = 0.0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                susceptibility += compute_correlation(field, L, i, j, k, dx, dy, dz);
            }
        }
    }

    // Reduction: all threads in block contribute to result
    __shared__ double shared_result[32];
    int tid = threadIdx.x % 32;
    int bid = threadIdx.x / 32;

    susceptibility /= (L * L * L - 1);
    shared_result[tid] = susceptibility; // Removed atomicAdd and if condition
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_result[tid] += shared_result[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, shared_result[0]);
    }
}
