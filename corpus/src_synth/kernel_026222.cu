// task: Calculate log-evidence using parallel tempering (float, average over temperatures)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float safe_log(float value) {
    return value <= 0.0f ? -1e30f : log(value);
}

extern "C" __global__ void kernel_entry(float* log_evidence, const float* temperatures, const float* energy_differences, int num_temperatures) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_temperatures) return;

    float temp = temperatures[idx];
    float deltaE = energy_differences[idx];
    float log_evidence_value = safe_log(1.0f + exp(-deltaE / temp));

    __shared__ float shared_log_evidence[256];
    shared_log_evidence[threadIdx.x] = log_evidence_value;
    __syncthreads();

    int s_idx = threadIdx.x;
    while (s_idx < blockDim.x) {
        if (s_idx + 1 < blockDim.x) {
            shared_log_evidence[s_idx] += safe_log(1.0f + exp(-deltaE / temperatures[idx + s_idx]));
        }
        s_idx += blockDim.x;
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        log_evidence[idx + 1] = safe_log(exp(shared_log_evidence[0]) - 1.0f); // Out-of-bounds write
    }
}
