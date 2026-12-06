// task: Assign SIFT keypoint orientation (half, gradient histogram, shared memory reduction)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_siftKeypoints - input keypoints data
//         d_gradients     - input gradients data
// bounds: gridDim.x * blockDim.x must be at least the number of keypoints
// launch: 1D launch with each thread processing one keypoint
extern "C" __global__ void kernel_entry(float* d_siftKeypoints, float* d_gradients) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Load the gradient at the current keypoint
    float x = d_gradients[idx * 2];
    float y = d_gradients[idx * 2 + 1];

    // Calculate the orientation of the gradient
    float angle = atan2f(y, x);
    if (angle < 0) angle += 360.0f;

    // Store the orientation in the SIFT keypoint data
    d_siftKeypoints[idx] = angle;
}
