// task: Embed `int` watermark using a public-key cryptography hash of the cover media.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   cover_ptr: pointer to the cover media data, watermark_int: integer representing the watermark,
// bounds: cover_ptr points to a valid memory location; watermark_int is a valid int
// launch: grid size and block size should be large enough to cover all elements of the cover data

extern "C" __global__ void kernel_entry(int* cover_ptr, const int& watermark_int) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < sizeof(int)) {
        // Perform a simple hash by XORing the current element with the watermark
        int temp = cover_ptr[idx];
        __syncthreads();  // Missing barrier here
        cover_ptr[idx] ^= watermark_int;
    }
}
