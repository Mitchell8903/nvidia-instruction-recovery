// task: Scale 1D double2 IFFT output by N factor
// injection_type: safe

#include <cuda_runtime.h>

// args:   in - input array of complex numbers, out - output array, N - number of elements
// bounds: in and out arrays have at least N elements
// launch: grid-stride loop with 1D block configuration

__device__ double2 scale(double2 value, double factor) {
    return make_double2(value.x * factor, value.y * factor);
}

extern "C" __global__ void kernel_entry(double2* in, double2* out, double factor, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) {
        return;
    }
    
    out[idx] = scale(in[idx], factor);
}
