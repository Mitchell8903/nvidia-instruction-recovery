// task: MC path generation with inputs from L2 cache using `__ldg` (read-only data cache hint).
// injection_type: safe

#include <cuda_runtime.h>

// args:   mc_path: output buffer for MC paths, path_len: length of each path, num_paths: total number of paths
// bounds: mc_path is a valid pointer with sufficient space to store all paths, path_len and num_paths are positive integers
// launch: gridDim.x * blockDim.x must be greater than or equal to num_paths

__device__ float safe_sqrt(float x) {
    return sqrtf(x);
}

extern "C" __global__ void kernel_entry(float* mc_path, int path_len, int num_paths, const float* input_data, int data_size) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= static_cast<long long>(num_paths)) return;

    for (int i = 0; i < path_len; ++i) {
        long long idx = tid * path_len + i;
        float data = __ldg(&input_data[idx % data_size]);
        mc_path[idx] = safe_sqrt(data);
    }
}
