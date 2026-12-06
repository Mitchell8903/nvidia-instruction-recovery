// task: Extract `int` watermark and concurrently calculate `int` number of bit errors for error correction.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input array of int values, watermarks: output array of watermarks, num_errors: output array of bit error counts
// bounds: data has at least gridDim.x * blockDim.x elements
// launch: 1D grid and block size

extern "C" __global__ void kernel_entry(int* data, int* watermarks, int* num_errors) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    int watermark = 0;
    int error_count = 0;

    for (int i = 0; i < sizeof(int) * 8; ++i) {
        const int bit = (data[idx] >> i) & 1;
        watermark |= (bit << i);
        if (bit != ((idx >> i) & 1)) error_count++;
    }

    num_errors[idx] = error_count; // Remove __syncthreads() here
    watermarks[idx] = watermark;
}
