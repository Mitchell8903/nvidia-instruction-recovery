// task: Schedule multiple `struct ParticleInteraction {int p1_id; int p2_id; long time;}` events into a global sorted array using `atomic_add` for index.
// injection_type: waw_data_race

#include <cuda_runtime.h>

struct ParticleInteraction {
    int p1_id;
    int p2_id;
    long time;
};

extern "C" __global__ void kernel_entry(ParticleInteraction *events, int num_events, ParticleInteraction *sorted_events) {
    __shared__ ParticleInteraction shared_data[256];
    
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < num_events) {
        shared_data[threadIdx.x] = events[idx];
    }
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            int i = threadIdx.x * 2;
            if (shared_data[i].time > shared_data[i + 1].time) {
                ParticleInteraction temp = shared_data[i];
                shared_data[i] = shared_data[i + 1];
                shared_data[i + 1] = temp;
            }
        }
        __syncthreads();
    }

    // Injected WAW race
    sorted_events[threadIdx.x] = shared_data[threadIdx.x]; // Removed atomic_add and threadIdx check

}
