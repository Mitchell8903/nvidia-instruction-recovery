// task: Generate chrominance DC difference array (int, global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input chrominance data (char*), out: output DC difference array (int*)
// bounds: width: int, height: int
// launch: grid stride loop, block size 1x1

__device__ __forceinline__ void calculateDCDifference(const char* in, int* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long index = y * width + x;
        int dcValue = in[index] - 128; // Assuming 8-bit chrominance values
        out[index] = dcValue; // Remove __syncthreads() here to introduce WAR race
    }
}

extern "C" __global__ void kernel_entry(const char* in, int* out, int width, int height) {
    calculateDCDifference(in, out, width, height);
}
