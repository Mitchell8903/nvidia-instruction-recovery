// task: Calculate per-pixel reward based on target image matching (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_image: float pointer to the input image data, 
//         target_image: float pointer to the target image data,
//         output_rewards: float pointer to store the per-pixel rewards,
//         width: int width of the images,
//         height: int height of the images
// bounds: width and height must be positive integers
// launch: 1D grid-stride loop over all pixels

extern "C" __global__ void kernel_entry(const float* input_image, const float* target_image, float* output_rewards, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * static_cast<long long>(height)) {
        int x = static_cast<int>(idx % width);
        int y = static_cast<int>(idx / width);

        float input_pixel = input_image[idx];
        float target_pixel = target_image[idx];

        // Introduce barrier divergence
        if (threadIdx.x < 16) {
            __syncthreads();
        }

        // Calculate the reward as the negative absolute difference between input and target pixels
        output_rewards[idx] = -fabs(input_pixel - target_pixel);
    }
}
