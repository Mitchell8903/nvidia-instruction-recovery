// task: Compute N quaternion dot products for similarity scoring (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   q1 - first quaternion array, q2 - second quaternion array, n - number of quaternions, results - output dot product array
// bounds: q1 and q2 must be at least 4*n floats long, results must be at least n floats long
// launch: gridDim.x*blockDim.x >= n

extern "C" __global__ void kernel_entry(float *q1, float *q2, int n, float *results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float dot = q1[idx * 4] * q2[idx * 4] +
                    q1[idx * 4 + 1] * q2[idx * 4 + 1] +
                    q1[idx * 4 + 2] * q2[idx * 4 + 2] +
                    q1[idx * 4 + 3] * q2[idx * 4 + 3];
        results[idx] = dot; // Removed __syncthreads() that separates write and read phases
    }
}
