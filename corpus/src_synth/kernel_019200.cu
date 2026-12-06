// task: SSD cost for half images (9x9 window, shared memory, fused sum)
// injection_type: safe

#include <cuda_runtime.h>

// args:   img_data:  input image data, shared by threads
//         width:     image width in pixels
//         height:    image height in pixels
// bounds: width >= 9, height >= 9
// launch: (width + 8) / 9 * ((height + 8) / 9), min(1024, blockDim.x)
extern "C" __global__ void kernel_entry(char* img_data, int width, int height) {
    __shared__ char shared_img[9][9];

    int x = blockIdx.x * 9 + threadIdx.x;
    int y = blockIdx.y * 9 + threadIdx.y;

    if (x < width && y < height) {
        for (int i = 0; i < 9; ++i) {
            for (int j = 0; j < 9; ++j) {
                shared_img[i][j] = img_data[(y + i) * width + x + j];
            }
        }

        __syncthreads();

        float sum = 0.0f;
        for (int i = 0; i < 9; ++i) {
            for (int j = 0; j < 9; ++j) {
                sum += shared_img[i][j];
            }
        }

        // Assuming output is a float array
        extern __shared__ char out_shared[];
        float* out_ptr = reinterpret_cast<float*>(out_shared);
        atomicAdd(out_ptr, sum);
    }
}
