// task: Calculate population diversity based on average pairwise distance (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, float* result, int n) {
    // args:   data - input data array, result - output diversity result, n - number of elements
    // bounds: n >= 0
    // launch: grid-stride loop over pairs, shared memory for reduction

    __shared__ float distances[32];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j;

    float sum_distance = 0.0f;
    int count = 0;

    if (i <= n) { // out-of-bounds READ: change '<' to '<='
        for (j = i + 1; j < n; ++j) {
            float distance = fabs(data[i] - data[j]); // oob_read: change 'data[i]' to 'data[i + 1]'
            if (distance > 0.0f) {
                sum_distance += distance;
                ++count;
            }
        }
    }

    distances[tid] = sum_distance;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) {
            distances[tid] += distances[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[blockIdx.x] = count > 0 ? distances[0] / count : 0.0f;
    }
}
