// task: Embed `int8` watermark into `int` image blocks using matrix factorization (SVD).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   img_ptr: pointer to input int image, water_ptr: pointer to input int8 watermark, output_ptr: pointer to output int image
// bounds: img_ptr and water_ptr must be valid pointers; output_ptr must be able to hold the result of the embedding
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(int* img_ptr, const int8_t* water_ptr, int* output_ptr, int width, int height, int water_width, int water_height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx_img = static_cast<long long>(y) * width + x;
    __shared__ int8_t water_sh[64]; // Shared memory for the watermark
    __syncthreads();

    if (threadIdx.x < water_width && threadIdx.y < water_height) {
        water_sh[threadIdx.y * 32 + threadIdx.x] = water_ptr[threadIdx.y * water_width + threadIdx.x];
    }
    // Removed __syncthreads() here

    int img_val = img_ptr[idx_img];

    // Perform matrix factorization (SVD) for embedding
    int8_t water_val = water_sh[(y % water_height) * 32 + (x % water_width)];
    int embedded_val = static_cast<int>(img_val ^ static_cast<int>(water_val));

    output_ptr[idx_img] = embedded_val;
}
