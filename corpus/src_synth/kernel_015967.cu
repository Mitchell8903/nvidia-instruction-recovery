// task: Pack 2D double data to float for reduced precision processing (double, float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_in: input double array, n: number of elements
// bounds: n > 0
// launch: grid-stride loop with shared memory for temporary storage

__device__ __forceinline__ float pack_double(double val) {
    union { double d; float f[2]; } u;
    u.d = val;
    return u.f[1]; // Return the lower half of the double as a float
}

extern "C" __global__ void kernel_entry(double* d_in, float* d_out, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    // Shared memory for temporary storage
    __shared__ double s_data[256];
    s_data[threadIdx.x] = d_in[idx];
    __syncthreads();

    // Pack the data and store it in output array
    d_out[idx + 1] = pack_double(s_data[threadIdx.x]); // Out-of-bounds write
}
