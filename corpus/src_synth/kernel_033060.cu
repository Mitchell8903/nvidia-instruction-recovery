// task: Generate 521-bit random integer for NIST P-521 scalar multiplication
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *output, char *input) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const long long idx = static_cast<long long>(tid);

    if (idx >= 521 / sizeof(char)) return;

    output[idx] = input[idx]; // Race condition introduced here
}
