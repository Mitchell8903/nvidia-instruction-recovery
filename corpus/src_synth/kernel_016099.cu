// task: Mask out grid cells above a certain altitude for atmospheric simulations (int8).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input/output int8 array of size width*height, where each element represents altitude
// bounds: width and height are positive integers
// launch: grid dim = (width/32 + 1, height), block dim = (32, 1)

extern "C" __global__ void kernel_entry(int8_t *data, int width, int height, int8_t threshold) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const long long index = y * width + x;
        __syncthreads(); // Removed barrier
        if (data[index] > threshold) {
            data[index] = 0;
        }
    }
}
