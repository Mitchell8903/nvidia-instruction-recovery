// task: Compute GLOH descriptor (half, log-polar grid, 8 orientations)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_image: [w, h, c] float4 image data, radius: int radius of log-polar grid, num_orientations: int number of orientations for GLOH descriptor
// bounds: input_image dimensions are at least 2x2, radius > 0, num_orientations is a power of two between 8 and 512
// launch: grid stride loop over image pixels, block size depends on GPU capabilities
extern "C" __global__ void kernel_entry(float4* input_image, int w, int h, int c, float4* output_descriptors, int radius, int num_orientations) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h) return;

    int x = idx % w;
    int y = idx / w;

    // Compute log-polar coordinates
    float cx = static_cast<float>(w) / 2.0f;
    float cy = static_cast<float>(h) / 2.0f;
    float dx = x - cx;
    float dy = y - cy;
    float r = sqrt(dx * dx + dy * dy);
    if (r == 0.0f) return; // Avoid log(0)
    float theta = atan2(dy, dx);

    // Initialize descriptor
    float4 descriptor = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Compute descriptor components
    for (int o = 0; o < num_orientations; ++o) {
        float orientation_angle = static_cast<float>(o) * M_PI / num_orientations;
        float cos_diff = __cosf(orientation_angle - theta);
        if (cos_diff > 0.5f) { // Threshold for edge detection
            int r_idx = static_cast<int>((r - radius + 1.0f) / (2 * radius)); // Normalize radius to grid
            if (r_idx >= 0 && r_idx < radius) {
                descriptor.x += cos_diff;
                descriptor.y += sin(orientation_angle);
                descriptor.z += cos(orientation_angle);
                descriptor.w += tan(orientation_angle);
            }
        }
    }

    // Store descriptor in output array
    int desc_idx = idx * num_orientations / 8; // Assuming each pixel contributes to 8 descriptors
    output_descriptors[desc_idx].x = descriptor.x; // WAW data race: replace atomicAdd with non-atomic write
    output_descriptors[desc_idx].y = descriptor.y;
    output_descriptors[desc_idx].z = descriptor.z;
    output_descriptors[desc_idx].w = descriptor.w;
}
