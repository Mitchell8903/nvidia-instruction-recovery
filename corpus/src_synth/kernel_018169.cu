// task: Compute SIFT keypoint descriptor (half, 128-dim, without L1-normalization)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float gaussian_filter(float x, float sigma) {
    return exp(-(x * x) / (2.0f * sigma * sigma)) / (sqrt(2.0f * M_PI) * sigma);
}

__device__ float compute_descriptor_element(float* img, int w, int h, int x, int y, float scale, float i, float j) {
    const float radius = 3.5f;
    float sum = 0.0f;

    for (int k = -3; k <= 3; ++k) {
        for (int l = -3; l <= 3; ++l) {
            int nx = x + k * scale;
            int ny = y + l * scale;
            if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                float gx = gaussian_filter(k, radius);
                float gy = gaussian_filter(l, radius);
                sum += img[ny * w + nx] * gx * gy * cosf(2.0f * M_PI * i * k * scale / radius) * sinf(2.0f * M_PI * j * l * scale / radius);
            }
        }
    }

    return sum;
}

extern "C" __global__ void kernel_entry(char* x, int w, int h, float scale, int pos_x, int pos_y, float* desc) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 128) {
        int i = idx / 4; // angle index
        int j = idx % 4; // orientation index

        // Swap the order of read and write to introduce WAR data race
        float value = compute_descriptor_element((float*)x, w, h, pos_x, pos_y, scale, i, j);
        desc[idx] = value; // This line should be after __syncthreads() if missing or misplaced
    }
}
