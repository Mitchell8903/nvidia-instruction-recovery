// task: Perform sparse vector-vector outer product for environment features (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a - input vector of size n, b - input vector of size m, c - output matrix of size n x m
// bounds: n > 0, m > 0, both a and b are not null
// launch: gridDim.x * blockDim.x should be at least n, gridDim.y * blockDim.y should be at least m
extern "C" __global__ void kernel_entry(const float* a, const float* b, float* c, int n, int m) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < n && idy < m) {
        __syncthreads(); // Remove this barrier
        c[idx * m + idy] = a[idx] * b[idy];
    }
}
