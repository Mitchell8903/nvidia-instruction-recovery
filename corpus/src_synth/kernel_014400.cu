// task: 1D forward Haar DWT with L1 norm calculation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, float* norms, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) return;

    __shared__ float shared_data[1024];
    shared_data[threadIdx.x] = data[idx];

    for (int s = 1; s < blockDim.x; s <<= 1) {
        int j = threadIdx.x - s;
        if (j >= 0) {
            float d = abs(shared_data[j] - shared_data[j + s]);
            shared_data[threadIdx.x] += d;
        }
    }

    __syncthreads();

    norms[idx] = shared_data[0];
}
