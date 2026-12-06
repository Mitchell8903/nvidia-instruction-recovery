// task: CEM compute self inductance (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input array, n: size of the array
// bounds: 0 <= idx < n
// launch: grid stride loop

__device__ float compute_self_inductance(const float* data, int idx, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (i != idx) {
            sum += __powf(data[i] - data[idx], 2);
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* result, const float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Remove the __syncthreads() to introduce a WAR race
        result[idx] = compute_self_inductance(data, idx, n);
    }
}
