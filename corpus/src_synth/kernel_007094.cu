// task: Compute time-dependent correlation functions for velocity autocorrelation (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input velocity data, dt: time step, corr_time: correlation time
// bounds: data is at least (gridSize * blockDim.x) elements long
// launch: gridSize * blockDim.x must be even for symmetry in correlation function

extern "C" __global__ void kernel_entry(double* data, double dt, double corr_time, int* result) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = bid * blockDim.x + tid;

    extern __shared__ double shared[];

    if (gid < gridDim.x * blockDim.x / 2) {
        shared[tid] = data[gid];
    } else {
        shared[tid] = data[gridDim.x * blockDim.x - gid - 1];
    }
    // Removed __syncthreads()

    double sum = 0.0;
    for (int t = 0; t < corr_time / dt; ++t) {
        if (gid + t * blockDim.x < gridDim.x * blockDim.x && gid - t * blockDim.x >= 0) {
            sum += shared[tid] * shared[gid - t * blockDim.x];
        }
    }
    __syncthreads();

    result[bid] = static_cast<int>(sum);
}
