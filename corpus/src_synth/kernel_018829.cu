// task: Apply a custom 3x3 stencil operator with `double` precision for segmentation
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_image: input image data
// bounds: in_image dimensions are width x height, assume power of two
// launch: 1D block size (warp size), grid size (width * height / warp_size)
extern "C" __global__ void kernel_entry(double* in_image, double* out_image, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        const int x = idx % width;
        const int y = idx / width;

        // Inject WAW data race by removing the atomicAdd and serialisation check
        double sum = 0.0;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                const int nx = x + i;
                const int ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    out_image[idx] += in_image[ny * width + nx]; // Non-atomic write
                }
            }
        }

        out_image[idx] /= 9.0;
    }
}
