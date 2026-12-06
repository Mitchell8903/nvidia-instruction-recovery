// task: Compute per-atom pressure tensor contribution (double, shared memory).
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_pressure: output tensor of doubles, size (3,3)
//         d_distances: input distances between atoms as floats, size (N, N)
// bounds: N <= 1024
// launch: (N+255)/256, 1

__device__ double compute_pressure(double dist) {
    return 1.0 / (dist * dist); // Example pressure function
}

extern "C" __global__ void kernel_entry(double* d_pressure, const float* d_distances, int N) {
    extern __shared__ double s_pressure[];
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double sum = 0.0;
    for (int j = -1; j <= 1; ++j) {
        int row = idx + j;
        if (row < 0 || row >= N) continue;
        for (int k = -1; k <= 1; ++k) {
            int col = idx + k;
            if (col < 0 || col >= N) continue;
            sum += compute_pressure(d_distances[row * N + col]);
        }
    }

    s_pressure[threadIdx.x] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_pressure[threadIdx.x] += s_pressure[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        int atom_idx = blockIdx.x * blockDim.x;
        d_pressure[atom_idx * 3 + 0] = s_pressure[0];
        d_pressure[atom_idx * 3 + 1] = s_pressure[0];
        d_pressure[atom_idx * 3 + 2] = s_pressure[0];
    }
}
