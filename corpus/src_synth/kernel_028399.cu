// task: In-place mean subtraction for float MFCC features (per-utterance)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* mfcc_features, int num_frames, int num_coeffs) {
    // args:   mfcc_features - pointer to MFCC feature matrix (float), num_frames - number of utterance frames (int), num_coeffs - number of MFCC coefficients (int)
    // bounds: num_frames > 0, num_coeffs > 0
    // launch: grid stride loop over frames

    const int frame_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (frame_id >= num_frames) return;

    __shared__ float sum[128]; // Adjust size based on max block size
    sum[threadIdx.x] = 0.0f;
    __syncthreads();

    for (int coeff_id = 0; coeff_id < num_coeffs; ++coeff_id) {
        const int feature_index = frame_id * num_coeffs + coeff_id;
        sum[threadIdx.x] += mfcc_features[feature_index];
    }
    __syncthreads();

    // Reduce to one thread
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum[threadIdx.x] += sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Store mean in shared memory and sync
    float global_sum = sum[0]; // Removed the if (threadIdx.x == 0) guard
    __syncthreads();

    // Subtract mean from features
    for (int coeff_id = 0; coeff_id < num_coeffs; ++coeff_id) {
        const int feature_index = frame_id * num_coeffs + coeff_id;
        mfcc_features[feature_index] -= global_sum / num_frames / num_coeffs;
    }
}
