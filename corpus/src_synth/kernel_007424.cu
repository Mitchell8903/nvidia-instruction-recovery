// task: Apply a specific type of flux limiter (e.g., Superbee) to reconstructed values (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float superbee(float uL, float uC, float dU) {
    float r1 = fminf(fmaxf(uC - uL, 0.0f), fmaxf(2 * (uC - uL), 0.0f)) / dU;
    float r2 = fminf(fmaxf(dU, 0.0f), fmaxf(2 * dU, 0.0f)) / dU;
    return fminf(r1, r2);
}

extern "C" __global__ void kernel_entry(float* uL, float* uC, float* uR, char* limiterType, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return; // Bounds check

    float dU = uR[idx] - uL[idx];
    float fL = uL[idx];
    float fC = uC[idx];
    float fR = uR[idx];

    switch (*limiterType) {
        case 'S':
            result[idx] = superbee(fL, fC, dU);
            break;
        default:
            result[idx] = 0.5f; // Default to linear if unrecognized limiter
            break;
    }

    // Inject WAW data race: remove the conditional write guard
    atomicAdd(&result[idx], 1.0f); // Use atomicAdd instead of plain write
}
