// task: In-place natural logarithmic compression of half Mel energies
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float safe_log(float x) {
    return x <= 0.0f ? -1.0e20f : logf(x);
}

extern "C" __global__ void kernel_entry(float* mel_energies, int num_elements) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(num_elements)) return;

    // Perform natural logarithmic compression without atomicity
    mel_energies[index] = safe_log(mel_energies[index]);
}
