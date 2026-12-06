// task: RTM time step for adjoint propagation, acoustic 3D, single precision, shared memory
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input data (float*), out: output data (float*), size: size of data (int)
// bounds: size > 0, in and out are aligned to float boundary
// launch: gridDim.x * blockDim.x >= size

__device__ void adjoint_propagation(float& out, const float& in) {
    // Implement the adjoint propagation logic here
    // For example:
    out = in * 2.0f;
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= static_cast<long long>(size)) {
        return;
    }

    adjoint_propagation(out[idx], in[idx]);
}
