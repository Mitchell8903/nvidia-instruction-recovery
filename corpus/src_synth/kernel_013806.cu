// task: Tumor detection, float, intensity-based region growing, 3D
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   image_data: 3D float array containing the image data
//         threshold: float value representing the intensity threshold for region growing
//         output_mask: 3D char array to store the segmentation result
// bounds: The dimensions of the input image are assumed to be known at compile time.
// launch: Grid-stride loop, assumes power-of-two grid and block sizes.

extern "C" __global__ void kernel_entry(float* image_data, float threshold, char* output_mask, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    const int idx = z * width * height + y * width + x;
    output_mask[idx] = image_data[idx] > threshold ? 1 : 0; // Removed atomic write
}
