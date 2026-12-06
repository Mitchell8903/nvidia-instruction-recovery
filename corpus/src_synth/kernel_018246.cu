// task: Compute GLOH descriptor (float32, log-polar grid, 17 bins per sector)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input_image, char* output_descriptor,
    int image_width, int image_height, int num_sectors, int bin_count)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= image_width || y >= image_height) return;

    const float u = static_cast<float>(x - image_width / 2);
    const float v = static_cast<float>(y - image_height / 2);

    // Convert to polar coordinates
    const float r = sqrt(u * u + v * v);
    const float theta = atan2(v, u) * (180.0f / M_PI);

    if (r == 0.0f) return;

    const int sector_index = static_cast<int>(theta / (360.0f / num_sectors));
    const int bin_index = static_cast<int>((log(r) / log(2.0f)) * bin_count / r);
    const int descriptor_index = sector_index * bin_count + bin_index;

    output_descriptor[descriptor_index] = 1.0f; // Replace atomicAdd with non-atomic write

    __syncthreads();
}
