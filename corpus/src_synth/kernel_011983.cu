// task: Intersection of two sorted float arrays with epsilon comparison.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* a, float* b, float* c, int n_a, int n_b, float epsilon) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_a || idx >= n_b) return;

    __shared__ float shared_a[256];
    __shared__ float shared_b[256];

    int s_idx_a = threadIdx.x;
    int s_idx_b = threadIdx.x;

    // Load data into shared memory
    if (s_idx_a < n_a && idx == s_idx_a) {
        shared_a[s_idx_a] = a[idx];
    } else {
        shared_a[s_idx_a] = 0.0f;
    }
    if (s_idx_b < n_b && idx == s_idx_b) {
        shared_b[s_idx_b] = b[idx];
    } else {
        shared_b[s_idx_b] = 0.0f;
    }

    // Remove __syncthreads() here to introduce WAR race
    // __syncthreads();

    // Intersection logic
    float val_a = shared_a[threadIdx.x];
    float val_b = shared_b[threadIdx.x];

    if (fabs(val_a - val_b) <= epsilon) {
        c[idx] = val_a; // or val_b, as they are equal within epsilon
    } else {
        c[idx] = 0.0f;
    }
}
