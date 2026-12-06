// task: Per-frame variance normalization of 39 float MFCC features
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* mfcc_features, float* variances, int num_frames) {
    const int frame_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (frame_id >= num_frames) {
        return;
    }
    
    float sum = 0.0f;
    float sum_of_squares = 0.0f;
    
    for (int i = 0; i < 39; ++i) {
        const int idx = frame_id * 39 + i;
        if (idx >= num_frames * 39) {
            break;
        }
        
        sum += mfcc_features[idx];
        sum_of_squares += mfcc_features[idx] * mfcc_features[idx];
    }
    
    __syncthreads();
    
    const float mean = sum / 39.0f;
    const float variance = sum_of_squares / 39.0f - mean * mean;
    
    if (variance > 1e-6) {
        for (int i = 0; i < 39; ++i) {
            const int idx = frame_id * 39 + i;
            if (idx >= num_frames * 39) {
                break;
            }
            
            mfcc_features[idx] -= mean; // WAW race introduced here
            mfcc_features[idx] /= sqrt(variance);
        }
    } else {
        for (int i = 0; i < 39; ++i) {
            const int idx = frame_id * 39 + i;
            if (idx >= num_frames * 39) {
                break;
            }
            
            mfcc_features[idx] -= mean; // WAW race introduced here
        }
    }
    
    variances[frame_id] = variance;
}
