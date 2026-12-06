// task: Calculate maximum absolute difference between two state vectors (double, L_inf norm, complex<double>)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double max_abs_diff(const double* vec1, const double* vec2, int size) {
    double diff = 0.0;
    for (int i = 0; i < size; ++i) {
        double abs_diff = fmax(fabs(vec1[i] - vec2[i]), 0.0);
        if (abs_diff > diff) {
            diff = abs_diff;
        }
    }
    return diff;
}

extern "C" __global__ void kernel_entry(const double* state1, const double* state2, int size, double* result) {
    __shared__ double shared_diff[512];
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    double local_diff = 0.0;
    if (idx < size) {
        local_diff = max_abs_diff(state1 + idx, state2 + idx, 1);
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) { // Move __syncthreads() before the write instead of after it
            local_diff = fmax(local_diff, shared_diff[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        shared_diff[blockIdx.x] = local_diff;
    }

    __syncthreads();

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        double max_diff = 0.0;
        for (int i = 0; i < blockDim.y; ++i) {
            max_diff = fmax(max_diff, shared_diff[i]);
        }
        *result = max_diff;
    }
}
