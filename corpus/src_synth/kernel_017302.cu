// task: Simulate material fatigue for deformable objects (float stress_history, float fatigue_rate, atomic update)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   stress_history - input array of stress values
// bounds: each thread processes one element in the stress history array
// launch: grid-stride loop over the entire array

__device__ float calculateFatigue(float stress, float fatigueRate) {
    return stress * (1.0f + fatigueRate);
}

extern "C" __global__ void kernel_entry(const float* stress_history, const float fatigue_rate, float* output, int num_elements) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= num_elements) {
        return;
    }

    // Shared memory to hold the current stress value
    __shared__ float shared_stress[256];
    shared_stress[threadIdx.x] = stress_history[index];

    __syncthreads();

    // Calculate fatigue for the current thread's element
    float fatigue_stress = calculateFatigue(shared_stress[threadIdx.x], fatigue_rate);

    __syncthreads();

    // Write the result back to global memory (out-of-bounds write)
    output[index + 1] = fatigue_stress;
}
