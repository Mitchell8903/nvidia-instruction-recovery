// task: Disparity map robust fitting using Huber loss (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   img1: input image 1 (char), img2: input image 2 (char), disparity_map: output disparity map (short)
// bounds: img1 and img2 are of size [height][width], disparity_map is of size [height][width]
// launch: grid stride loop, each thread processes a single pixel

__device__ float huber_loss(float error, float delta) {
    if (error > delta) {
        return 0.5 * (delta * delta + 2 * (error - delta));
    } else {
        return 0.5 * error * error;
    }
}

extern "C" __global__ void kernel_entry(char* img1, char* img2, short* disparity_map, int width, int height, float delta) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int index1 = y * width + x;
        int index2 = index1 - disparity_map[index1];

        char pixel1 = img1[index1];
        char pixel2 = img2[index2];

        float error = abs(pixel1 - pixel2);
        float loss = huber_loss(error, delta);

        // Write back the computed disparity value
        disparity_map[index1] = static_cast<short>(disparity_map[index1]);
    }
}
