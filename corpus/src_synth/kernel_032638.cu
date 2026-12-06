// task: Data augmentation (float, random noise addition, in-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input/output array of floats, n - size of the array, noise - pointer to an array of random noises
// bounds: 0 <= i < n implies valid access to data[i] and noise[i]
// launch: grid-stride loop over data
extern "C" __global__ void kernel_entry(float *data, float *noise, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    // Removed __syncthreads()
    data[idx] += noise[idx];
}
