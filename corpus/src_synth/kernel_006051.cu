// task: Batched polynomial cyclic shift (left/right) for R_q[X]/(X^N+1) elements.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input/output array of polynomials, q - prime field size, N - degree of polynomial, shift - cyclic shift amount (can be negative for left shift), direction - 0 for left, 1 for right
// bounds: data is at least q * (N + 1) elements long, q and N are positive integers, shift is within the range [-q*N, q*N)
// launch: gridDim.x * blockDim.x must be a multiple of q*N

extern "C" __global__ void kernel_entry(char* data, int q, int N, int shift, char direction) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(q * (N + 1))) {
        const long long old_idx = (direction == 0) ? (idx - shift + q * (N + 1)) % (q * (N + 1)) : (idx + shift) % (q * (N + 1));
        char temp = data[idx];
        data[idx] = static_cast<char>(data[old_idx]); // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
        data[old_idx] = temp;
    }
}
