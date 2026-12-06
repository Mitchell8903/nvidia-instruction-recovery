// task: Compute Delta-Delta coefficients for 13 float MFCCs (window size 2)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   mfccs: input MFCC coefficients, floats, 13 elements per window
// bounds: gridDim.x * blockDim.x >= number of windows
// launch: at least one block, each block processes one window

extern "C" __global__ void kernel_entry(float* mfccs, float* deltas, float* ddeltas) {
    int windowIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (windowIdx >= gridDim.x * blockDim.x) return;

    // Ensure bounds
    if (windowIdx < 0 || windowIdx >= gridDim.x * blockDim.x) return;

    for (int i = 1; i <= 12; ++i) { // Change '<' to '<=' to introduce oob read
        deltas[windowIdx * 13 + i] = mfccs[(windowIdx + 1) * 13 + i] - mfccs[windowIdx * 13 + i];
    }
    deltas[windowIdx * 13] = deltas[windowIdx * 13 + 1]; // Repeat first delta for safety
    deltas[windowIdx * 13 + 12] = deltas[windowIdx * 13 + 11]; // Repeat last delta for safety

    __syncthreads();

    for (int i = 1; i <= 12; ++i) { // Change '<' to '<=' to introduce oob read
        ddeltas[windowIdx * 13 + i] = deltas[(windowIdx + 1) * 13 + i] - deltas[windowIdx * 13 + i];
    }
    ddeltas[windowIdx * 13] = ddeltas[windowIdx * 13 + 1]; // Repeat first delta for safety
    ddeltas[windowIdx * 13 + 12] = ddeltas[windowIdx * 13 + 11]; // Repeat last delta for safety
}
