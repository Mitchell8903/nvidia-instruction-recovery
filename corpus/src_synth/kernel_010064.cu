// task: Compute maximum possible payoff (float) across multiple option types for a given path.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   payoff_data - float pointer to store payoffs, path - float array representing the price path, option_types - int array indicating the type of each option, num_paths - number of paths, num_options - number of options per path
// bounds: 0 <= i < num_paths * num_options
// launch: grid stride loop with blockDim.x == num_options and gridDim.x == num_paths

__device__ float max_payoff(float a, float b) {
    return fmaxf(a, b);
}

extern "C" __global__ void kernel_entry(float* payoff_data, const float* path, const int* option_types, int num_paths, int num_options) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_paths * num_options)) return;

    int option_type = option_types[idx];
    float current_price = path[idx];

    float payoff = 0.0f;
    switch (option_type) {
        case 1: // Call option
            payoff = fmaxf(current_price - 100.0f, 0.0f);
            break;
        case 2: // Put option
            payoff = fmaxf(100.0f - current_price, 0.0f);
            break;
        default:
            break;
    }

    __shared__ float shared_payoff[256];
    shared_payoff[threadIdx.x] = payoff;

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_payoff[threadIdx.x] = max_payoff(shared_payoff[threadIdx.x], shared_payoff[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        payoff_data[idx] = shared_payoff[0];
    }
}
