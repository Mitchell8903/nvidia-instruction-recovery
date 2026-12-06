// task: Convert YCbCr 4:4:4 to RGB (int, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   ycbcr444_data: pointer to input YCbCr 4:4:4 data in global memory
//         rgb_data:    pointer to output RGB data in global memory
// bounds: input and output arrays are large enough for the conversion
// launch: grid stride loop, each thread handles one pixel

__device__ int clip(int value) {
    return max(0, min(255, value));
}

extern "C" __global__ void kernel_entry(const char* ycbcr444_data, short* rgb_data) {
    const long long idx = (blockIdx.x * blockDim.x + threadIdx.x) / 3;
    if (idx >= gridDim.x * blockDim.x / 3) return;

    const int Y = ycbcr444_data[0 + idx * 3];
    const int Cb = ycbcr444_data[1 + idx * 3];
    const int Cr = ycbcr444_data[2 + idx * 3];

    short R = clip(Y + 1.402f * (Cr - 128));
    short G = clip(Y - 0.34414f * (Cb - 128) - 0.71414f * (Cr - 128));
    short B = clip(Y + 1.772f * (Cb - 128));

    // WAW race: multiple threads write to the same memory address
    rgb_data[idx] = R << 16 | G << 8 | B;
}
