// task: Monte Carlo Integration for float 3D sphere volume (f(x,y,z)=1 inside sphere) with per-block partial sums to global memory using Sobol quasi-random sequences random numbers from texture memory
// injection_type: war_data_race

#include <cuda_runtime.h>

#define BLOCK_SIZE 256
#define SAMPLES_PER_THREAD 32

// args:   samples: number of samples per thread, radius: sphere radius, center: sphere center (x,y,z), out: pointer to global memory for partial sums
// bounds: samples > 0, radius > 0, center within grid bounds, out is valid pointer to enough space
// launch: gridDim.x * blockDim.x >= number of threads needed

__device__ float sobol3d(long long idx) {
    // Implement Sobol sequence generation for 3D points
    // This is a simplified version and should be replaced with actual Sobol implementation
    return static_cast<float>(idx);
}

extern "C" __global__ void kernel_entry(int samples, float radius, float center[3], float *out) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int tidx = tid + bid * blockDim.x;

    float sum = 0.0f;

    for (int i = tid; i < samples; i += blockDim.x * gridDim.x) {
        // Generate random point using Sobol sequence
        float x = sobol3d(tidx * 3 + i);
        float y = sobol3d(tidx * 3 + i + 1);
        float z = sobol3d(tidx * 3 + i + 2);

        // Scale to sphere coordinates
        x = (x - 0.5f) * radius * 2;
        y = (y - 0.5f) * radius * 2;
        z = (z - 0.5f) * radius * 2;

        // Check if point is inside the sphere
        if (x * x + y * y + z * z <= radius * radius) {
            sum += 1.0f;
        }
    }

    __shared__ float shared_sum[BLOCK_SIZE];
    int i = threadIdx.x;
    shared_sum[i] = sum;

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (i < s) {
            shared_sum[i] += shared_sum[i + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(out, shared_sum[0]);
    }

    // Introduce WAR data race
    __shared__ int tmp[BLOCK_SIZE];
    tmp[tid] = i; // Write to shared memory without a barrier
    __syncthreads(); // Missing barrier here

    if (tid == 0) {
        *out += tmp[0]; // Read from shared memory after the barrier
    }
}
