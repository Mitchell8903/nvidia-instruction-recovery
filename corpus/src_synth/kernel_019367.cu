// task: Reproject disparity to 3D point cloud with confidence (float disparity, float confidence)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* d_disparity - input disparity map, float* d_confidence - input confidence map, float* d_point_cloud - output point cloud, float* d_point_confidence - output point confidence
// bounds: 2D dimensions of the disparity/confidence maps (width, height), grid and block sizes are as needed
// launch: Grid stride loop with dynamic shared memory for per-thread cache

extern "C" __global__ void kernel_entry(float* d_disparity, float* d_confidence, float* d_point_cloud, float* d_point_confidence, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const float disparity = d_disparity[y * width + x];
        const float confidence = d_confidence[y * width + x];

        // Check for valid disparity and confidence
        if (!isnan(disparity) && !isnan(confidence)) {
            const float u = static_cast<float>(x);
            const float v = static_cast<float>(y);

            // Camera parameters (example values, adjust as needed)
            const float fx = 500.0f;
            const float fy = 500.0f;
            const float cx = width * 0.5f;
            const float cy = height * 0.5f;

            // Reproject to 3D point
            const float z = fx / disparity;
            const float x_3d = (u - cx) * z / fx;
            const float y_3d = (v - cy) * z / fy;

            // Store result
            d_point_cloud[y * width * 3 + x * 3] = x_3d; // Race condition here
            d_point_cloud[y * width * 3 + x * 3 + 1] = y_3d;
            d_point_cloud[y * width * 3 + x * 3 + 2] = z;

            d_point_confidence[y * width + x] = confidence;
        }
    }
}
