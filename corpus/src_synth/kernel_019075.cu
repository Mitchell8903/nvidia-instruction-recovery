// task: Flow refinement convolution (float, takes features and initial flow)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   features: input features, float* 
//        init_flow: initial flow vectors, float*
//        output_flow: refined flow vectors, float*
//        width: image width, int
//        height: image height, int
// bounds: width and height must be positive
// launch: width * height threads per block, 1 block per grid

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(
    const float* features,
    const float* init_flow,
    float* output_flow,
    int width,
    int height
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (long long)width * height) {
        int x = static_cast<int>(idx % width);
        int y = static_cast<int>(idx / width);

        float fx, fy;
        float f1x, f1y;
        float d;

        // Initialize with initial flow
        output_flow[idx * 2] = init_flow[idx * 2];
        output_flow[idx * 2 + 1] = init_flow[idx * 2 + 1];

        // Apply a simple flow refinement using nearest neighbor feature interpolation
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                int nx = x + dx;
                int ny = y + dy;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    long long feature_idx = static_cast<long long>(ny * width + nx);
                    fx = features[feature_idx * 2];
                    fy = features[feature_idx * 2 + 1];

                    d = distance(x, y, nx, ny);
                    if (d > 0.0f) {
                        float weight = 1.0f / d;
                        output_flow[idx * 2] += fx * weight; // WAW race here
                        output_flow[idx * 2 + 1] += fy * weight; // WAW race here
                    }
                }
            }
        }

        // Normalize the refined flow
        float norm = sqrtf(output_flow[idx * 2] * output_flow[idx * 2] + output_flow[idx * 2 + 1] * output_flow[idx * 2 + 1]);
        if (norm > 0.0f) {
            output_flow[idx * 2] /= norm;
            output_flow[idx * 2 + 1] /= norm;
        }
    }
}
