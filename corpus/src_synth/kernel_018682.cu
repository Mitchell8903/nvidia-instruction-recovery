// task: Compute data term (unary potentials) for foreground/background based on pixel intensity (`float`)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   img_data: [in] - Pointer to input image data, float*.
//         fg_threshold: [in] - Foreground threshold value, float.
//         bg_threshold: [in] - Background threshold value, float.
//         unary_fg: [out] - Pointer to output unary foreground potential array, float*.
//         unary_bg: [out] - Pointer to output unary background potential array, float*.
// bounds: img_data points to a 2D image with width 'width' and height 'height'.
// launch: Grid stride loop over image pixels.

__device__ float calculate_unary_potential(float pixel_intensity, float threshold) {
    return (pixel_intensity < threshold) ? -1.0f : 1.0f;
}

extern "C" __global__ void kernel_entry(float* img_data, float fg_threshold, float bg_threshold,
                                         float* unary_fg, float* unary_bg,
                                         int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width) * height) {
        const int row = idx / width;
        const int col = idx % width;

        const float pixel_intensity = img_data[idx];
        unary_fg[idx] = calculate_unary_potential(pixel_intensity, fg_threshold); // Removed atomicAdd
        unary_bg[idx] = calculate_unary_potential(pixel_intensity, bg_threshold); // Removed atomicAdd
    }
}
