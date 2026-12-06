// task: Compute a robust loss for flow (e.g., Huber loss for (Ix*u + Iy*v + It))
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float huber_loss(float diff, float delta) {
    if (diff < -delta)
        return -delta * (diff + 0.5f * delta);
    else if (diff > delta)
        return delta * (diff - 0.5f * delta);
    else
        return 0.5f * diff * diff;
}

extern "C" __global__ void kernel_entry(const float* Ix, const float* Iy, const float* It, const float* u, const float* v, const float* t, float* loss, int width, int height, float delta) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int x = idx % width;
        int y = idx / width;

        float predicted_flow_x = Ix[y * width + x] * u[idx]; // OOB read here
        float predicted_flow_y = Iy[y * width + x] * v[idx];
        float error = It[y * width + x] - (predicted_flow_x * Ix[y * width + x] + predicted_flow_y * Iy[y * width + x]);
        loss[idx] = huber_loss(error, delta);
    }
}
