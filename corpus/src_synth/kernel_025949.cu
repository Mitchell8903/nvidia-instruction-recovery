// task: Generate random int8 for a specific byte-level mask.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   out: output buffer, mask: 128-bit mask, size: number of elements to process
// bounds: size must be a multiple of 16
// launch: 1D grid with block size of 128 threads

extern "C" __global__ void kernel_entry(char* out, unsigned long long* mask, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int base = bid * blockDim.x + tid;
    const int stride = blockDim.x * gridDim.x;

    for (long long i = base; i < static_cast<long long>(size); i += stride) {
        unsigned long long m = mask[i >> 4];
        out[i] = __byte_perm(m, 0, i & 7);
    }
}
