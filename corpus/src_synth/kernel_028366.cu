// task: Compute Delta coefficients for 20 half MFCCs (window size 3)
// injection_type: safe

#include <cuda_runtime.h>

// args:   inputMFCCs: pointer to input MFCC coefficients, length 20*3 = 60
// bounds: 0 <= i < 20 (each block computes one half-MFCC)
// launch: gridDim.x * blockDim.x == 20
extern "C" __global__ void kernel_entry(float* outputDeltaCoeffs, const float* inputMFCCs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 20) {
        float mfcc1 = inputMFCCs[idx * 3];
        float mfcc2 = inputMFCCs[idx * 3 + 1];
        float mfcc3 = inputMFCCs[idx * 3 + 2];

        // Compute Delta coefficients
        outputDeltaCoeffs[idx] = (mfcc3 - mfcc1) / 2.0f;
    }
}
