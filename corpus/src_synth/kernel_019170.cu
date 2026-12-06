// task: Compute image features for flow tracking (e.g., ORB, BRIEF)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   img1: input image 1, img2: input image 2, keypoints1: array of keypoints in img1, keypoints2: array of keypoints in img2, descriptors1: output descriptors for img1, descriptors2: output descriptors for img2
// bounds: img1 and img2 have the same dimensions; keypoints are within the image bounds
// launch: grid stride loop over keypoints

extern "C" __global__ void kernel_entry(const char* img1, const char* img2, const int* keypoints1, const int* keypoints2, float* descriptors1, float* descriptors2) {
    const int key_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (key_idx >= gridDim.x * blockDim.x) return;

    const int key_x1 = keypoints1[key_idx] % 4096; // Assuming max image width of 4096
    const int key_y1 = keypoints1[key_idx] / 4096;
    const int key_x2 = keypoints2[key_idx] % 4096;
    const int key_y2 = keypoints2[key_idx] / 4096;

    float descriptor1[32];
    float descriptor2[32];

    for (int i = 0; i < 32; ++i) {
        // Example feature computation: simple difference
        descriptor1[i] = img1[(key_y1 + i % 8) * 4096 + key_x1] - img1[(key_y1 + (i % 8) + 4) * 4096 + key_x1];
        descriptor2[i] = img2[(key_y2 + i % 8) * 4096 + key_x2] - img2[(key_y2 + (i % 8) + 4) * 4096 + key_x2];
    }

    // WAW data race vulnerability injection
    descriptors1[key_idx * 32] = descriptor1[0]; // Removed atomicAdd
    descriptors1[key_idx * 32 + 1] = descriptor1[1]; // Removed atomicExch

    descriptors2[key_idx * 32] = descriptor2[0]; // Removed atomicCAS
    descriptors2[key_idx * 32 + 1] = descriptor2[1]; // Removed atomicAdd
}
