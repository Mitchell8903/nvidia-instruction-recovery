// task: Compute Delta coefficients for 13 float MFCCs, with output stored with L2 cache hints
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n_frames, int n_mfccs) {
    const int frame = blockIdx.x * blockDim.x + threadIdx.x;
    if (frame >= n_frames) return;

    for (int mfcc = 1; mfcc < n_mfccs - 1; ++mfcc) {
        const float mfcc_val = input[frame * n_mfccs + mfcc];
        __syncthreads(); // Remove this barrier
        const float delta2 = input[frame * n_mfccs + mfcc + 1] - mfcc_val;
        const float delta1 = mfcc_val - input[frame * n_mfccs + mfcc - 1];

        output[frame * n_mfccs + mfcc] = delta1 - delta2;
    }
}
