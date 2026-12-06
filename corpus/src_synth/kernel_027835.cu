// task: Invert phase of `float` audio samples (C[i] = -A[i])
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float invert_phase(float sample) {
    return -sample;
}

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) {
        return;
    }
    // Removed synchronization barrier
    C[idx] = invert_phase(A[idx]); // Race condition here
}
