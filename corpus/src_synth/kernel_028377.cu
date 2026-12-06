// task: Compute Delta coefficients for 13 float MFCCs (double precision accumulation)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float distance(float a, float b) {
    return fabsf(a - b);
}

extern "C" __global__ void kernel_entry(float* mfccs, float* deltas, int numCoeffs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= numCoeffs - 1) { // Change '<' to '<='
        deltas[idx] = distance(mfccs[idx + 1], mfccs[idx]);
    }
}
