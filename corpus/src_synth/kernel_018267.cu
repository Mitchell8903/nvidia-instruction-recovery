// task: Filter keypoints by edge response (float32, discard keypoints on edges)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   image_data: [input] 2D array of grayscale pixel values
// bounds: image_width and image_height must be multiples of blockDim.x and blockDim.y respectively
// launch: image_width * image_height threads with grid stride loop

extern "C" __global__ void kernel_entry(float* image_data, float* edge_responses, int image_width, int image_height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= image_width || y >= image_height) {
        return;
    }

    int index = y * image_width + x;
    float edge_response = edge_responses[index];

    if (edge_response > 0.1f) { // discard keypoints with low edge response
        __syncthreads(); // Add synchronization barrier here
        image_data[index] = 0.0f; // set pixel value to 0 (discard)
    }
}
