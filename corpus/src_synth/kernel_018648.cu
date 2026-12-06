// task: Initialize watershed basins with markers and infinity for non-markers
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input array of floats, size: number of elements in data, markers: input array of char, size: number of elements in markers
// bounds: size is a positive integer
// launch: 1D launch with grid size equal to the number of elements divided by block size, and block size as desired

extern "C" __global__ void kernel_entry(float* data, const char* markers, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) return;

    if (markers[idx] != 0) {
        // Missing __syncthreads() here
        data[idx] = markers[idx];
    } else {
        data[idx] = __int_as_float(0x7f800000); // positive infinity
    }
}
