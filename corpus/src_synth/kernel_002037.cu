// task: Perform bit-reversal permutation for 1D double2 input data
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: input double2 data, out_data: output double2 data, size: number of elements
// bounds: size must be a power of 2
// launch: grid-stride loop with block size equal to the number of threads

__device__ __forceinline__ double2 reverse_bits(double2 value) {
    unsigned long long bits = reinterpret_cast<unsigned long long&>(value);
    bits = ((bits & 0x5555555555555555ull) << 1) | ((bits & 0xaaaaaaaaaaaaaaaaull) >> 1);
    bits = ((bits & 0x3333333333333333ull) << 2) | ((bits & 0xccccccccccccccccull) >> 2);
    bits = ((bits & 0x0f0f0f0f0f0f0f0full) << 4) | ((bits & 0xf0f0f0f0f0f0f0f0ull) >> 4);
    bits = ((bits & 0x00ff00ff00ff00ffull) << 8) | ((bits & 0xff00ff00ff00ff00ull) >> 8);
    bits = ((bits & 0x0000ffff0000ffffull) << 16) | ((bits & 0xffff0000ffff0000ull) >> 16);
    bits = ((bits & 0x00000000ffffffffull) << 32) | ((bits & 0xffffffff00000000ull) >> 32);
    return reinterpret_cast<double2&>(bits);
}

extern "C" __global__ void kernel_entry(double2* in_data, double2* out_data, int size) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<unsigned int>(size)) {
        __syncthreads(); // Remove this barrier
        double2 reversed = reverse_bits(in_data[idx]);
        out_data[idx] = reversed;
    }
}
