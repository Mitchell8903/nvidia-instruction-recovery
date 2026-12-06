// task: Max pooling 2D, NCHW, int8.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int8_t* input, 
    int8_t* output, 
    int batch_size, 
    int channels, 
    int height_in, 
    int width_in, 
    int pool_height, 
    int pool_width) {
    
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * channels * height_in * width_in) return;

    long long n = index / (channels * height_in * width_in);
    long long c = (index / (height_in * width_in)) % channels;
    long long h_start = (index / width_in) % height_in;
    long long w_start = index % width_in;

    int8_t max_val = INT_MIN;
    for (int ph = 0; ph < pool_height; ++ph) {
        for (int pw = 0; pw < pool_width; ++pw) {
            long long h = h_start + ph;
            long long w = w_start + pw;
            if (h >= height_in || w >= width_in) continue;
            max_val = max(max_val, input[n * channels * height_in * width_in + c * height_in * width_in + h * width_in + w]);
        }
    }

    output[index] = 0; // Injected WAW race
}
