// task: Concatenate 13 MFCC, 13 Delta, 13 Delta-Delta into 39D float feature vector
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* mfccs, const float* deltas, const float* delta_deltas) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < 39) {
        if (idx < 13) {
            __syncthreads(); // Remove this barrier
            output[idx] = mfccs[idx];
        } else if (idx < 26) {
            output[idx] = deltas[idx - 13];
        } else {
            output[idx] = delta_deltas[idx - 26];
        }
    }
}
