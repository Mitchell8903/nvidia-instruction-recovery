// task: Populate a small lookup table in constant memory (int, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__constant__ int c_lut_int[1024];
__constant__ float c_lut_float[1024];

extern "C" __global__ void kernel_entry(int* lut_size, int* lut_int, float* lut_float) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= *lut_size) return;

    // Removed the missing __syncthreads()
    c_lut_int[tid] = lut_int[tid];
    c_lut_float[tid] = lut_float[tid];
}
