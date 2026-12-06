// task: Compute covariance matrix of a point cloud (double3, warp-level reduction).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double3* points, double* covar, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdim = blockDim.x;

    // Warp-level reduction to compute covariance matrix elements
    extern __shared__ double sdata[];

    // Initialize shared memory for the diagonal and off-diagonal elements
    if (tid < 9) {
        sdata[tid] = 0.0;
    }
    // __syncthreads(); // Removed synchronization barrier

    const int point_idx = bid * bdim + tid;
    if (point_idx >= n) return;

    double3 p = points[point_idx];
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            sdata[tid * 9 + i * 3 + j] += p.x * p.y;
            sdata[tid * 9 + i * 3 + j] += p.z * p.y;
            sdata[tid * 9 + i * 3 + j] += p.x * p.z;
        }
    }

    // __syncthreads(); // Removed synchronization barrier

    // Perform warp-level reduction to accumulate shared memory values
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            for (int i = 0; i < 9; ++i) {
                sdata[tid * 9 + i] += sdata[(tid + s) * 9 + i];
            }
        }
        __syncthreads();
    }

    // Write the results to global memory
    if (tid == 0) {
        for (int i = 0; i < 9; ++i) {
            covar[bid * 9 + i] = sdata[i];
        }
    }
}
