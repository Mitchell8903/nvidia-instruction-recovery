// task: Apply NS Rule 1 and Rule 3 simultaneously for a 1D grid (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input array, len: length of the array
// bounds: len > 0
// launch: grid size == 1, block size == len

__device__ int ns_rule_1(int a, int b) {
    if (a > b) return 1;
    return 0;
}

__device__ int ns_rule_3(int a, int b) {
    if (a < b) return 1;
    return 0;
}

extern "C" __global__ void kernel_entry(const int* data, int len, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= static_cast<long long>(len)) return;

    int result = ns_rule_1(data[idx], data[(idx + 1) % len]) & ns_rule_3(data[idx], data[(idx - 1 + len) % len]);
    if (threadIdx.x < len / 2) { __syncthreads(); }
    output[idx] = result;
}
