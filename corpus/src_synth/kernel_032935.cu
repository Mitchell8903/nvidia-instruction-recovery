// task: Compute the phase of each complex amplitude (float, atan2f, from complex<float>)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   c: input complex amplitudes (float), n: number of elements
// bounds: n > 0
// launch: grid-stride loop over n elements

extern "C" __global__ void kernel_entry(float* c, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Out-of-bounds write vulnerability
        float phase = atan2f(c[idx * 2 + 1], c[idx * 2]);
        c[idx] = phase; // Writing one past the end of the array
    }
}
