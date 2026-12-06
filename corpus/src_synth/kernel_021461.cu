// task: Batched update of float whale positions for multiple pods
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pod_count: number of pods, pod_size: size of each pod, dt: time step
// bounds: pod_count > 0, pod_size > 0, dt >= 0
// launch: (pod_count * pod_size) / blockDim.x * gridDim.x

extern "C" __global__ void kernel_entry(int pod_count, int pod_size, float dt, float* whales) {
    const long long pod_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (pod_id >= static_cast<long long>(pod_count)) return;

    for (int i = 0; i < pod_size; ++i) {
        const long long index = pod_id * pod_size + i;
        float* whale = &whales[index];

        // Update position based on velocity
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        whale[0] += whale[2] * dt; // x position
        whale[1] += whale[3] * dt; // y position

        // Apply boundary conditions (wrap around)
        if (whale[0] < 0) whale[0] += 1.0f;
        else if (whale[0] >= 1.0f) whale[0] -= 1.0f;

        if (whale[1] < 0) whale[1] += 1.0f;
        else if (whale[1] >= 1.0f) whale[1] -= 1.0f;
    }
}
