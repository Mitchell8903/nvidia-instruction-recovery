// task: Generate keypoint response map (float32, aggregated Harris and DoG scores)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_img: input image data (char), width: image width (int), height: image height (int)
// bounds: width > 0, height > 0
// launch: grid-stride loop
extern "C" __global__ void kernel_entry(const char* in_img, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) {
        return;
    }

    const int idx = y * width + x;
    const char* img_data = in_img + idx;

    // Compute Harris and DoG scores here
    // Example: float harris_score = compute_harris(img_data);
    //          float dog_score = compute_dog(img_data);

    // Aggregate scores (pseudo-code)
    // out_response_map[idx] = harris_score + dog_score;
}

// Injected WAR data race vulnerability by removing the __syncthreads() barrier
