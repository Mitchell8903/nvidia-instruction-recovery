// task: Linear 1D interpolation of float values packed into int32 (2 values per int32)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data: input data, packed as floats in int32_t, size: number of elements to interpolate
// bounds: 0 <= index < size - 1
// launch: grid-stride loop with min(size - 1, block_size) * grid_dim.x threads

extern "C" __global__ void kernel_entry(float* out_data, const int32_t* in_data, int size, float alpha) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(size - 1)) {
        long long i = static_cast<long long>(idx);
        long long j = i + 1;

        float x_i = __int_as_float(in_data[i]);
        float x_j = __int_as_float(in_data[j]);  // Moved read after write

        out_data[idx] = (1.0f - alpha) * x_i + alpha * x_j;
    }
}
