// task: Calculate portfolio value per path (double, dot product of assets and weights)
// injection_type: safe

#include <cuda_runtime.h>

// args:   values - array of asset values for all paths, shape [num_paths * num_assets]
//         weights - array of weights for assets, shape [num_assets]
//         out - output array to store portfolio value per path, shape [num_paths]
// bounds: num_paths and num_assets are positive
// launch: 1D grid-stride loop over paths with block size 256

__device__ double dot_product(double* a, const double* b, int length) {
    double sum = 0.0;
    for (int i = 0; i < length; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(double* values, const double* weights, double* out, int num_paths, int num_assets) {
    long long path_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (path_id < num_paths) {
        out[path_id] = dot_product(&values[path_id * num_assets], weights, num_assets);
    }
}
