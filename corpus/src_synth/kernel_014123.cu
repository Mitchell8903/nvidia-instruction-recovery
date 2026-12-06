// task: 1D inverse Haar DWT on half data (out-of-place)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    long long i = static_cast<long long>(idx);
    long long j = N / 4 - i + 1; // Shifted by +1
    output[i] = input[j];
}
