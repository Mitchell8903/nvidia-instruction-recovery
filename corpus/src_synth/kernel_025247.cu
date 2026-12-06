// task: General: Fill a buffer with random float values using a PRNG
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   buf - output buffer to fill with random floats, size - number of elements in the buffer, seed - initial seed for the PRNG
// bounds: size > 0, seed is arbitrary
// launch: grid-stride loop; any launch config

extern "C" __global__ void kernel_entry(float* buf, int size, unsigned int seed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    unsigned int s = seed ^ static_cast<unsigned int>(idx);
    for (int i = 0; i < 32; i++) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
    }
    __syncthreads(); // Removed
    buf[idx] = static_cast<float>(s) / 4294967295.0f;
}
