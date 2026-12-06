// task: Image gradient magnitude, float, 3D, using Prewitt operator, out-of-place
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_image: input 3D image data, out_image: output 3D image data, width: image width, height: image height, depth: image depth
// bounds: width > 0, height > 0, depth > 0, all indices are within bounds after prewitt kernel access
// launch: grid stride loop, shared memory not used

extern "C" __global__ void kernel_entry(float* in_image, float* out_image, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= 1 && x < width - 1 && y >= 1 && y < height - 1 && z >= 1 && z < depth - 1) {
        float gx = (
            in_image[(z-1)*height*width + (y-1)*width + (x-1)] +
            2 * in_image[(z-1)*height*width + (y-1)*width + x] +
            in_image[(z-1)*height*width + (y-1)*width + (x+1)] -
            in_image[(z+1)*height*width + (y-1)*width + (x-1)] -
            2 * in_image[(z+1)*height*width + (y-1)*width + x] -
            in_image[(z+1)*height*width + (y-1)*width + (x+1)]
        );

        float gy = (
            in_image[(z-1)*height*width + (y-1)*width + x] +
            2 * in_image[(z-1)*height*width + y*width + x] +
            in_image[(z-1)*height*width + (y+1)*width + x] -
            in_image[(z+1)*height*width + (y-1)*width + x] -
            2 * in_image[(z+1)*height*width + y*width + x] -
            in_image[(z+1)*height*width + (y+1)*width + x]
        );

        float gz = (
            in_image[(z-1)*height*width + y*width + x] +
            2 * in_image[z*height*width + y*width + x] +
            in_image[(z+1)*height*width + y*width + x] -
            in_image[(z-1)*height*width + y*width + (x-1)] -
            2 * in_image[z*height*width + y*width + (x-1)] -
            in_image[(z+1)*height*width + y*width + (x-1)]
        );

        out_image[z*height*width + y*width + x] = sqrtf(gx * gx + gy * gy + gz * gz);
    }
}
