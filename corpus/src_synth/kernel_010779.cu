// task: Calculate standard deviation of payoffs (float, vector reduction)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: float array of payoffs; N: number of elements in the array
// bounds: N > 0
// launch: grid-stride loop; block size multiple of warp size

extern "C" __global__ void kernel_entry(float* data, int N, float* result) {
    extern __shared__ float shared[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = blockDim.x * bid + tid;

    if (gid >= N) return;

    // Load data into shared memory
    shared[tid] = data[gid];
    // Removed __syncthreads() here

    // Reduction to find mean
    float sum = 0.0f;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sum += shared[tid + s];
        __syncthreads();
    }
    if (tid == 0) shared[0] = sum;

    // Reduction to find variance
    float diff = 0.0f;
    for (int i = gid; i < N; i += blockDim.x * gridDim.x) {
        diff += (data[i] - shared[0]) * (data[i] - shared[0]);
    }
    sum = 0.0f;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sum += shared[tid + s];
        __syncthreads();
    }
    if (tid == 0) shared[0] = diff;

    // Write result to global memory
    if (gid == 0) {
        *result = sqrtf(shared[0] / N);
    }
}
