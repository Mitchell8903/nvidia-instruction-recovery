// task: Compute 1D out-of-place double2 radix-4 FFT (non-power-of-2 size via zero-padding)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input[] - input array of double2, output[] - output array of double2, size - size of the FFT, pad_size - zero-padding size
// bounds: size > 0, pad_size >= size
// launch: grid stride loop with size + pad_size

extern "C" __global__ void kernel_entry(double2* input, double2* output, int size, int pad_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size + pad_size) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        if (idx < size) {
            output[idx] = input[idx];
        } else {
            output[idx] = make_double2(0.0, 0.0);
        }
    }
}
