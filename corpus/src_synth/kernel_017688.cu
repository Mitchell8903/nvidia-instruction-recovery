// task: Batched calculation of N quaternion conjugates (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* quats, float* results, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float q0 = quats[idx * 4];
    float q1 = quats[idx * 4 + 1];
    float q2 = quats[idx * 4 + 2];
    float q3 = quats[idx * 4 + 3];

    results[idx * 4]     = q0; // Read before write, no syncthreads
    __syncthreads();            // Missing sync here
    results[idx * 4 + 1] = -q1;
    results[idx * 4 + 2] = -q2;
    results[idx * 4 + 3] = -q3;
}
