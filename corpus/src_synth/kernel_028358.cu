// task: Compute Delta coefficients for 20 half MFCCs (window size 2)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* mfccs, char* deltas, int num_frames) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_frames - 2) return;

    const int frame_size = 20 * sizeof(float);
    float prev_mfcc[20];
    float curr_mfcc[20];
    float next_mfcc[20];

    // Load previous, current, and next MFCC frames
    for (int i = 0; i < 20; ++i) {
        prev_mfcc[i] = *(float*)&mfccs[(idx - 1) * frame_size + i * sizeof(float)];
        curr_mfcc[i] = *(float*)&mfccs[idx * frame_size + i * sizeof(float)];
        next_mfcc[i] = *(float*)&mfccs[(idx + 2) * frame_size + i * sizeof(float)]; // Out-of-bounds read
    }

    // Compute delta coefficients
    for (int i = 0; i < 20; ++i) {
        deltas[idx * frame_size + i * sizeof(float)] = 
            next_mfcc[i] - prev_mfcc[i];
    }
}
