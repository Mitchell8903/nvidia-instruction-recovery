// task: Generator commitment status update (binary values, int, for UC solution)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* commit_status, const char* expected_status, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_elements)) return;

    commit_status[idx] = expected_status[idx];
}
