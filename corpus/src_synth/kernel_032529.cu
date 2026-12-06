// task: Distance matrix calculation for ligand-receptor (float, global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x_coords, y_coords, z_coords - float arrays representing coordinates of ligands and receptors
// bounds: x_coords, y_coords, z_coords are of length N (ligand count + receptor count)
// launch: grid size must be at least (N+1)/2, block size must be 32

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2));
}

extern "C" __global__ void kernel_entry(float* x_coords, float* y_coords, float* z_coords, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long N = gridDim.x * blockDim.x;

    if (idx < N) {
        for (long long j = 0; j < N; ++j) {
            __shared__ float shared_x1, shared_y1, shared_z1, shared_x2, shared_y2, shared_z2;
            shared_x1 = x_coords[j % (N / 2)];
            shared_y1 = y_coords[j % (N / 2)];
            shared_z1 = z_coords[j % (N / 2)];
            shared_x2 = x_coords[(N - 1 + j) % (N / 2)];
            shared_y2 = y_coords[(N - 1 + j) % (N / 2)];
            shared_z2 = z_coords[(N - 1 + j) % (N / 2)];
            __syncthreads(); // Remove this barrier
            result[idx * N + j] = distance(shared_x1, shared_y1, shared_z1, shared_x2, shared_y2, shared_z2);
        }
    }
}
