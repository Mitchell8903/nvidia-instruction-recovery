// task: RoI feature extraction with dynamic batch size (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_features: pointer to float features of each region of interest (RoIs), [dynamic_batch_size, roi_height, roi_width]
//         output_features: pointer to store extracted features, [dynamic_batch_size, feature_size]
// bounds: dynamic_batch_size > 0, roi_height > 0, roi_width > 0, feature_size > 0
// launch: (gridSize.x * blockDim.x) >= dynamic_batch_size
extern "C" __global__ void kernel_entry(const float* input_features, float* output_features, int dynamic_batch_size, int roi_height, int roi_width, int feature_size)
{
    long long roi_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (roi_index >= dynamic_batch_size) return;

    // Bounds check
    if (roi_index < 0 || roi_index >= dynamic_batch_size) return;

    for (int i = 0; i < feature_size; ++i)
    {
        output_features[roi_index * feature_size + i] = input_features[roi_index * roi_height * roi_width + i];
    }
}
