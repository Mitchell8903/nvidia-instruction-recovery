// task: SGM path aggregation (float, vertical T->B, adaptive P1/P2 from image gradient)
// injection_type: safe

#include <cuda_runtime.h>

// args:   img_data - input 4D tensor of size [batch_size, height, width, channels]
//         grad_map - input 3D tensor of size [batch_size, height, width] containing gradients
//         path_out - output 3D tensor of size [batch_size, height, width] for aggregated paths
// bounds: batch_size > 0, height > 0, width > 0, channels = 1
// launch: (blockSizeX, blockSizeY, 1) * ((width + blockSizeX - 1) / blockSizeX, (height + blockSizeY - 1) / blockSizeY, batch_size)

extern "C" __global__ void kernel_entry(float* img_data, float* grad_map, float* path_out, int batch_size, int height, int width) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int bz = blockIdx.z;

    const long long idx = bz * height * width + by * width + bx;

    if (tx >= width || ty >= height) {
        return;
    }

    float path_value = 0.0f;

    for (int x = tx; x < width; x += blockDim.x) {
        for (int y = ty; y < height; y += blockDim.y) {
            int pos_idx = bz * height * width + y * width + x;
            float grad_val = grad_map[pos_idx];
            float img_val = img_data[pos_idx];

            // Adaptive P1/P2 based on gradient
            float p1 = img_val - 0.5f * grad_val;
            float p2 = img_val + 0.5f * grad_val;

            // Aggregate paths (vertical T->B)
            path_value += max(p1, p2);
        }
    }

    path_out[idx] = path_value;
}
