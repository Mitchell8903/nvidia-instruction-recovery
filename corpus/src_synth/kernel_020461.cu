// task: Calculate the residual for CCSD equations, including connected and disconnected terms, float.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   ccsd_residuals (output), connected_terms (input), disconnected_terms (input), size (number of elements)
// bounds: size > 0
// launch: grid-stride loop with size threads

__device__ float compute_residual(float connected, float disconnected) {
    return connected + disconnected;
}

extern "C" __global__ void kernel_entry(float* ccsd_residuals, const float* connected_terms, const float* disconnected_terms, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= static_cast<long long>(size)) {
        return;
    }

    float connected = connected_terms[idx];
    float disconnected = disconnected_terms[idx];

    ccsd_residuals[idx] = compute_residual(connected, disconnected);
}
