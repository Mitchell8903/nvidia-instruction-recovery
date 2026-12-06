// task: CABAC binarization of motion vector difference (signed int16)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   mv_diff - input signed 16-bit integer array, output bitstream as char array, size - number of elements in mv_diff
// bounds: size > 0, mv_diff is properly allocated on device, bitstream has enough space for the resulting bits
// launch: grid stride loop over mv_diff

extern "C" __global__ void kernel_entry(short* mv_diff, char* bitstream, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    short diff = mv_diff[idx];
    int abs_diff = abs(diff);
    
    // CABAC encoding logic here
    // For simplicity, we'll just store the number of bits needed in the bitstream
    int bits_needed = 0;
    while (abs_diff > 0) {
        abs_diff >>= 1;
        bits_needed++;
    }

    __syncthreads(); // Remove this line to introduce WAR data race

    bitstream[idx] = bits_needed;
}
