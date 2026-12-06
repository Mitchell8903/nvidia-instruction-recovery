// task: Disparity map median filtering (int16, 3x3 window, shared memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input disparity map, output: filtered disparity map, width: image width, height: image height
// bounds: input and output have the same dimensions; 3x3 window assumes valid data within bounds
// launch: grid stride with at least (width + 5)/2 blocks in x and (height + 1)/2 blocks in y

__device__ int16_t median(int16_t* arr) {
    __shared__ int16_t sdata[9];
    int idx = threadIdx.x + threadIdx.y * blockDim.x;
    sdata[idx] = arr[idx];

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (idx < stride && idx + stride < 9)
            sdata[idx] = min(sdata[idx], sdata[idx + stride]);
        __syncthreads();
    }
    for (int stride = blockDim.x / 4; stride > 0; stride >>= 1) {
        if (idx < stride && idx + stride < 9)
            sdata[idx] = max(sdata[idx], sdata[idx + stride]);
        __syncthreads();
    }

    return sdata[0];
}

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width - 2 && y < height - 2) {
        __shared__ int16_t window[9];
        int idx = 0;
        for (int i = -1; i <= 1; ++i)
            for (int j = -1; j <= 1; ++j)
                window[idx++] = input[(y + i) * width + x + j];

        output[y * width + x] = median(window); // Removed __syncthreads()
    }
}
