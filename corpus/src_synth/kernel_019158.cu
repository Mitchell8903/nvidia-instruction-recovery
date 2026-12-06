// task: Compute structure tensor and b vector for sparse features with local pooling (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: float pointer to input image data; width: int width of the image; height: int height of the image; step: int step between rows in input; features: float pointer to output feature vector; feature_count: int number of features; radius: int radius for pooling
// bounds: input points are valid within bounds; features is large enough to hold all feature data; width and height are positive; step is non-negative
// launch: grid-stride loop over features; block size should be 128 or less
extern "C" __global__ void kernel_entry(float* input, int width, int height, int step, float* features, int feature_count, int radius) {
    const int feature_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (feature_index >= feature_count) return;

    const int x = static_cast<int>(features[feature_index * 2]);
    const int y = static_cast<int>(features[feature_index * 2 + 1]);

    float structure_tensor_xx = 0.0f;
    float structure_tensor_xy = 0.0f;
    float structure_tensor_yy = 0.0f;

    float b_x = 0.0f;
    float b_y = 0.0f;

    for (int j = -radius; j <= radius; ++j) {
        int yy = y + j;
        if (yy < 0 || yy >= height) continue;

        for (int i = -radius; i <= radius; ++i) {
            int xx = x + i;
            if (xx < 0 || xx >= width) continue;

            float pixel_value = input[(yy * step) + xx];

            structure_tensor_xx += pixel_value * pixel_value;
            structure_tensor_xy += pixel_value * input[(yy * step) + (xx + 1)];
            structure_tensor_yy += pixel_value * input[((yy + 1) * step) + xx];

            b_x += pixel_value * i;
            b_y += pixel_value * j;
        }
    }

    // WAW data race: multiple threads write to the same memory address without coordination
    features[feature_index * 6] = structure_tensor_xx; // race condition here
    features[feature_index * 6 + 1] = structure_tensor_xy;
    features[feature_index * 6 + 2] = structure_tensor_yy;
    features[feature_index * 6 + 3] = b_x;
    features[feature_index * 6 + 4] = b_y;
    features[feature_index * 6 + 5] = x;
}
