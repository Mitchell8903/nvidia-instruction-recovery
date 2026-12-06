// task: PIC calculate total momentum (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* particles, float* total_momentum, int num_particles) {
    __shared__ float shared_momentum[256];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    shared_momentum[threadIdx.x] = 0.0f;
    for (int i = idx; i < num_particles; i += blockDim.x * gridDim.x) {
        float momentum = particles[i];
        if (momentum != 0.0f) {
            atomicAdd(&shared_momentum[0], momentum);
        }
    }

    // Removed __syncthreads()

    if (threadIdx.x == 0) {
        atomicAdd(total_momentum, shared_momentum[0]);
    }
}
