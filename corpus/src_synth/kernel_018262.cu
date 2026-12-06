// task: Compute ORB-BRIEF descriptor (uint8, 128 bits, specific random seed for pattern)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   descriptors: output array of unsigned char[128] per thread
//         image: input grayscale image, uint8_t*
//         width: int, width of the image
//         height: int, height of the image
//         x: int, x-coordinate of the center pixel
//         y: int, y-coordinate of the center pixel
//         seed: unsigned int, random seed for pattern generation
// bounds: 0 <= x < width, 0 <= y < height
// launch: one thread per descriptor, grid-stride loop

extern "C" __global__ void kernel_entry(unsigned char* descriptors, const unsigned char* image, int width, int height, int x, int y, unsigned int seed) {
    const int idx = threadIdx.x;
    
    // Initialize shared memory
    __shared__ unsigned char shared_desc[16];
    if (idx < 16) {
        shared_desc[idx] = 0;
    }

    // Compute the ORB-BRIEF descriptor
    unsigned int pattern = seed ^ (x + y * width);
    for (int i = 0; i < 16; ++i) {
        int dx = 2 * (pattern >> (3 * i)) & 3;
        int dy = (pattern >> (3 * i + 1)) & 3;
        int nx = x + dx - 1;
        int ny = y + dy - 1;

        // Bounds check
        if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
            shared_desc[i] = image[ny * width + nx];
        } else {
            shared_desc[i] = 0;
        }
    }

    __syncthreads(); // Removed to introduce RAW race

    // Store the descriptor
    descriptors[idx] = 0;
    for (int i = 0; i < 16; ++i) {
        descriptors[idx] |= ((shared_desc[i] > image[y * width + x]) << i);
    }
}
