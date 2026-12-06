// task: Convert float array to double array (out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in - input float array, out - output double array, size - number of elements
// bounds: in and out arrays must have at least 'size' elements allocated
// launch: grid-stride loop over the elements

extern "C" __global__ void kernel_entry(const float* in, double* out, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(size)) {
        out[idx] = static_cast<double>(in[idx]); // Removed the sync to introduce WAR
    }
}
