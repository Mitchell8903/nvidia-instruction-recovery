// task: Perform 1D IFFT for double2, using `__atomic_add` for error summation
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data[input data array of double2], out_data[output data array of double2], size[size of the input array]
// bounds: size must be a power of two
// launch: grid-stride loop, block_size must be a power of two

__device__ void ifft_helper(double2 *in_data, double2 *out_data, int size) {
    __shared__ double2 shared_data[32];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx < size) {
        shared_data[tid] = in_data[idx];
    } else {
        shared_data[tid] = make_double2(0.0, 0.0);
    }
    __syncthreads();

    // Perform IFFT using a grid-stride loop
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            double2 a = shared_data[tid];
            double2 b = shared_data[tid + stride];
            double2 sum = make_double2(a.x + b.x, a.y - b.y);
            double2 diff = make_double2(a.x - b.x, a.y + b.y);
            shared_data[tid] = sum;
            shared_data[tid + stride] = diff;
        }
        __syncthreads();
    }

    // Write result back to global memory
    if (idx < size) {
        out_data[idx] = shared_data[tid];
    }
}

extern "C" __global__ void kernel_entry(double2 *in_data, double2 *out_data, int size) {
    ifft_helper(in_data, out_data, size);
}
