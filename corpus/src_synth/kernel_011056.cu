// task: Project int64 column into an unsigned long long column (type cast).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int64_t* input, unsigned long long* output, size_t n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    output[idx] = static_cast<unsigned long long>(input[idx]);
}
