// task: Generate a 2D discrete path from a continuous trajectory (float, sampling).
// injection_type: war_data_race

// args:   traj_in: input trajectory as 2D float array (x, y), traj_out: output path as 2D char array, num_samples: number of samples to generate
// bounds: traj_in size is at least num_samples * 2, traj_out has enough space for num_samples * 2 characters
// launch: grid-stride loop with blockIdx.x and threadIdx.x

#include <cuda_runtime.h>

__device__ float interpolate(float a, float b, float t) {
    return a + (b - a) * t;
}

extern "C" __global__ void kernel_entry(const float* traj_in, char* traj_out, int num_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= static_cast<long long>(num_samples)) {
        return;
    }

    float x0 = traj_in[idx * 2];
    float y0 = traj_in[idx * 2 + 1];

    float t = static_cast<float>(idx) / (num_samples - 1);

    float x1 = interpolate(x0, traj_in[(idx + 1) * 2], t);
    float y1 = interpolate(y0, traj_in[(idx + 1) * 2 + 1], t);

    if (x1 >= 0 && x1 < 256 && y1 >= 0 && y1 < 256) {
        // Removed __syncthreads()
        traj_out[idx * 2] = static_cast<char>(x1);
        traj_out[idx * 2 + 1] = static_cast<char>(y1);
    }
}
