// task: Compute Delta coefficients for 13 float MFCCs (window size 3)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   mfccs: input MFCCs of size [batch_size, 13]
// bounds: batch_size > 0, block_size > 0
// launch: (block_size, 1, 1)

extern "C" __global__ void kernel_entry(float* mfccs, float* deltas) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int batch_size = gridDim.x;

    if (idx >= batch_size) return;

    float prev_mfcc = mfccs[idx * 13];
    float cur_mfcc = mfccs[idx * 13 + 2]; // OOB read here

    deltas[idx * 2] = cur_mfcc - prev_mfcc;
}
