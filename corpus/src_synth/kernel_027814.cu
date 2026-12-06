// task: Frame parallelism for motion estimation (multiple frames in flight)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src1[]: Pointer to the first frame data.
// bounds: src1 width, height, and pitch are multiples of 8 bytes.
// launch: Kernel should be launched with grid stride loop over all frames.

__device__ float calcDistance(float2 a, float2 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y));
}

extern "C" __global__ void kernel_entry(
    char* src1,
    int width,
    int height,
    int pitch,
    float threshold
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float2 pos1 = {static_cast<float>(threadIdx.x), static_cast<float>(threadIdx.y)};
    float minDist = 0.0f;
    int minFrame = -1;

    for (int frame = 0; frame < gridDim.x; ++frame) {
        char* src2 = src1 + (frame * pitch);
        float2 pos2 = {static_cast<float>(threadIdx.x), static_cast<float>(threadIdx.y)};
        float dist = calcDistance(pos1, pos2);

        if (dist < threshold && (minFrame == -1 || dist < minDist)) {
            minDist = dist;
            minFrame = frame;
        }
    }

    // Write result to shared memory or global memory
    extern __shared__ char shared_mem[];
    int* out = reinterpret_cast<int*>(shared_mem);
    out[threadIdx.x] = minFrame;

    __syncthreads();

    if (threadIdx.x == 0) {
        src1[idx * 4 + 3] = static_cast<char>(minFrame); // Assuming 4 channels per pixel
        src1[idx * 4 + 7] = static_cast<char>(minFrame); // Out-of-bounds write
    }
}
