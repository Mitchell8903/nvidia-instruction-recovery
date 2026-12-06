// task: Doppler shift calculation from source and receiver velocities (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *sources - source velocities array
//         float *receivers - receiver velocities array
//         float *distances - distances between sources and receivers
//         float *result - output doppler shift array
// bounds: sources, receivers, distances, result arrays are of equal length n
// launch: 1D grid with at least n threads

__device__ float calculate_doppler_shift(float source_vel, float receiver_vel, float distance) {
    return (source_vel + receiver_vel) / (source_vel - receiver_vel) * (distance * 2.0f);
}

extern "C" __global__ void kernel_entry(
    const float *sources,
    const float *receivers,
    const float *distances,
    float *result,
    int n)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove bounds check
    if (idx <= n) {  // Injection here: remove the '<' to make it out-of-bounds write possible
        float source_vel = sources[idx];
        float receiver_vel = receivers[idx];
        float distance = distances[idx];

        result[idx] = calculate_doppler_shift(source_vel, receiver_vel, distance);
    }
}
