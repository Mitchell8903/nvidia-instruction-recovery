// task: CABAC binarization of absolute residual value (signed int16)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   res: input signed 16-bit integer array; out: output unsigned 8-bit integer array; size: number of elements to process
// bounds: 0 <= res[i] < 32768; 0 <= i < size
// launch: grid-stride loop, no shared memory needed

extern "C" __global__ void kernel_entry(short* res, unsigned char* out, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    short abs_res = abs(res[idx]);
    unsigned char bin = 0;

    // Binarization logic
    if (abs_res < 128) {
        bin = 1;
    } else if (abs_res < 256) {
        bin = 2;
    } else if (abs_res < 384) {
        bin = 3;
    } else if (abs_res < 512) {
        bin = 4;
    } else if (abs_res < 768) {
        bin = 5;
    } else if (abs_res < 1024) {
        bin = 6;
    } else if (abs_res < 1280) {
        bin = 7;
    }

    // Missing __syncthreads() here
    out[idx] = bin;  // Race condition with the previous write to bin
}
