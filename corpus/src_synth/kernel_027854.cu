// task: Reverse `double` audio segment (out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   audioData - input and output buffer of doubles, size - number of elements to reverse
// bounds: size must be non-negative
// launch: grid-stride loop with size <= 1024

extern "C" __global__ void kernel_entry(double* audioData, int size) {
    if (size < 0) return; // Bounds check
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size / 2) return; // Only process the first half

    const long long otherIdx = static_cast<long long>(size - idx - 1);
    double temp = audioData[idx];
    audioData[idx] = audioData[otherIdx];
    audioData[otherIdx] = temp;
}
