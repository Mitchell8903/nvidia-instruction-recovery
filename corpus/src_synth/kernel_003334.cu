// task: Merge multiple photon maps into a single global map (float4, merge sort)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   photons - input photon map data (float4)
//        n_photons - number of photons in each input map
// bounds: n_photons > 0 and divisible by grid size
// launch: gridDim.x * blockDim.x == n_photons

extern "C" __global__ void kernel_entry(float4* photons, int n_photons) {
    __shared__ float4 shared_photons[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    if (idx < n_photons) {
        shared_photons[tid] = photons[idx];
    }
    __syncthreads();

    // Perform merge sort on shared memory
    for (int s = 1; s <= 256; s *= 2) {
        int i = tid;
        while (i + s < 256) {
            if (i % (2 * s) == 0 && shared_photons[i].x > shared_photons[i + s].x) {
                float4 temp = shared_photons[i];
                shared_photons[i] = shared_photons[i + s];
                shared_photons[i + s] = temp;
            }
            i += 2 * s;
        }
        __syncthreads();
    }

    if (tid < n_photons) {
        // Inject WAW race by removing the check
        photons[idx] = shared_photons[tid];  // WAW race here
    }
}
