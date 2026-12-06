// task: Apply complex conjugate to 1D double2 FFT output
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input/output array of double2, n - size of array
// bounds: n > 0, x[i] is initialized for all i in [0, n)
// launch: min(32, n) threads per block

__device__ __forceinline__ double2 complex_conjugate(double2 z) {
    return make_double2(z.x, -z.y);
}

extern "C" __global__ void kernel_entry(double2* x, long long n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Remove the sync here
        double2 temp = complex_conjugate(x[idx]);
        x[idx] = temp;  // Race condition introduced here
    }
}
