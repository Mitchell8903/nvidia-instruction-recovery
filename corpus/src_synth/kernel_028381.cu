// task: In-place calculation of Delta coefficients for 13 float MFCCs (sliding window)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* mfcc_in, 
    float* delta_out,
    int num_frames) {

    int frame = blockIdx.x * blockDim.x + threadIdx.x;

    if (frame >= num_frames) {
        return;
    }

    for (int i = 1; i < 13; ++i) {
        if (frame == 0) {
            __syncthreads(); // Added synchronization barrier
            delta_out[frame * 13 + i] = mfcc_in[(frame + 1) * 13 + i] - 2.0f * mfcc_in[frame * 13 + i];
        } else if (frame == num_frames - 1) {
            __syncthreads(); // Added synchronization barrier
            delta_out[frame * 13 + i] = 2.0f * mfcc_in[frame * 13 + i] - mfcc_in[(frame - 1) * 13 + i];
        } else {
            __syncthreads(); // Added synchronization barrier
            delta_out[frame * 13 + i] = mfcc_in[(frame + 1) * 13 + i] - mfcc_in[(frame - 1) * 13 + i];
        }
    }
}
