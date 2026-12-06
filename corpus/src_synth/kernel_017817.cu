// task: Perform watershed segmentation on a 2D distance map (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_distMap: input distance map, h_labels: output labels, width: image width, height: image height
// bounds: width and height are positive integers
// launch: grid stride loop, each thread processes one pixel

__device__ float clamp(float value) {
    return max(0.0f, min(value, 255.0f));
}

extern "C" __global__ void kernel_entry(const float* d_distMap, unsigned char* h_labels, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const float distValue = d_distMap[idx];

    // Initialize label to the pixel value
    h_labels[idx] = static_cast<unsigned char>(clamp(distValue));

    __syncthreads(); // Removed

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        const int upIdx = (y - 1) * width + x;
        const int downIdx = (y + 1) * width + x;
        const int leftIdx = y * width + (x - 1);
        const int rightIdx = y * width + (x + 1);

        if (distValue <= d_distMap[upIdx]) {
            h_labels[idx] = h_labels[upIdx];
        }
        if (distValue <= d_distMap[downIdx]) {
            h_labels[idx] = h_labels[downIdx];
        }
        if (distValue <= d_distMap[leftIdx]) {
            h_labels[idx] = h_labels[leftIdx];
        }
        if (distValue <= d_distMap[rightIdx]) {
            h_labels[idx] = h_labels[rightIdx];
        }
    }

    __syncthreads(); // Removed
}
