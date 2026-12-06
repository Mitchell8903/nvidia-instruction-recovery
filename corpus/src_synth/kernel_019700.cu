// task: Extract ORB features with rotated patches (uint8, texture cache).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   image: input image data as char*; width: image width as int; height: image height as int; keypoints: array of keypoints as int*; num_keypoints: number of keypoints as int; patch_size: size of the patch as int; output_features: output features as float*
// bounds: image dimensions are positive, keypoints and patch_size are non-negative
// launch: grid-stride loop over keypoints, block size is 32x1
extern "C" __global__ void kernel_entry(char* image, int width, int height, int* keypoints, int num_keypoints, int patch_size, float* output_features) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_keypoints) return;

    const int keypoint_x = keypoints[idx * 2];
    const int keypoint_y = keypoints[idx * 2 + 1];

    // Ensure the keypoint is within bounds
    if (keypoint_x < patch_size / 2 || keypoint_x >= width - patch_size / 2 ||
        keypoint_y < patch_size / 2 || keypoint_y >= height - patch_size / 2) {
        return;
    }

    const int patch_start = ((keypoint_y - patch_size / 2) * width + (keypoint_x - patch_size / 2)) * sizeof(char);
    float feature[128] = {0.0f}; // Assuming ORB feature size is 128

    for (int y = 0; y < patch_size; ++y) {
        for (int x = 0; x < patch_size; ++x) {
            const int offset = patch_start + ((y * width + x) * sizeof(char));
            // Out-of-bounds read: shift index by +1
            feature[y * patch_size + x] = static_cast<float>(image[offset + 1]); // Injection here
        }
    }

    // Rotate the patch if necessary
    for (int y = 0; y < patch_size / 2; ++y) {
        for (int x = 0; x < patch_size / 2; ++x) {
            const float temp = feature[y * patch_size + x];
            feature[y * patch_size + x] = feature[(patch_size - 1 - y) * patch_size + (patch_size - 1 - x)];
            feature[(patch_size - 1 - y) * patch_size + (patch_size - 1 - x)] = temp;
        }
    }

    // Store the output features
    const int feature_offset = idx * 128 * sizeof(float);
    for (int i = 0; i < 128; ++i) {
        output_features[feature_offset + i] = feature[i];
    }
}
